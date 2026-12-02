import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING, ClassVar

from pydantic import ConfigDict, Field, field_validator
from rich.text import Text

from openhands.sdk.event.types import ROOT_PARENT_ID, EventID, SourceType
from openhands.sdk.llm import ImageContent, Message, TextContent
from openhands.sdk.utils.models import DiscriminatedUnionMixin


if TYPE_CHECKING:
    from openhands.sdk.event.llm_convertible import ActionEvent

N_CHAR_PREVIEW = 500


class Event(DiscriminatedUnionMixin, ABC):
    """Base class for all events."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)
    id: EventID = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique event id (ULID/UUID)",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="Event timestamp",
    )  # consistent with V1
    source: SourceType = Field(..., description="The source of this event")
    parent_id: EventID | None = Field(
        default=None,
        description=(
            "Parent event id in the conversation tree. None for the root, or for "
            "legacy events predating the tree (see EventLog's effective-parent "
            "rule). Events sharing a parent_id are sibling branches."
        ),
    )

    @field_validator("id")
    @classmethod
    def _reject_reserved_id(cls, v: EventID) -> EventID:
        # ROOT_PARENT_ID is a reserved parent_id sentinel; an event whose id
        # equalled it would make its children look parentless in the tree.
        if v == ROOT_PARENT_ID:
            raise ValueError(f"Event id may not equal reserved sentinel {v!r}")
        return v

    @property
    def visualize(self) -> Text:
        """Return Rich Text representation of this event.

        This is a fallback implementation for unknown event types.
        Subclasses should override this method to provide specific visualization.
        """
        content = Text()
        content.append(f"Unknown event type: {self.__class__.__name__}")
        content.append(f"\n{self.model_dump()}")
        return content

    def __str__(self) -> str:
        """Plain text string representation for display."""
        return f"{self.__class__.__name__} ({self.source})"

    def __repr__(self) -> str:
        """Developer-friendly representation."""
        return (
            f"{self.__class__.__name__}(id='{self.id[:8]}...', "
            f"source='{self.source}', timestamp='{self.timestamp}')"
        )


class LLMConvertibleEvent(Event, ABC):
    """Base class for events that can be converted to LLM messages."""

    @abstractmethod
    def to_llm_message(self) -> Message:
        raise NotImplementedError()

    def __str__(self) -> str:
        """Plain text string representation showing LLM message content."""
        base_str = super().__str__()
        try:
            llm_message = self.to_llm_message()
            # Extract text content from the message
            text_parts = []
            for content in llm_message.content:
                if isinstance(content, TextContent):
                    text_parts.append(content.text)
                elif isinstance(content, ImageContent):
                    text_parts.append(f"[Image: {len(content.image_urls)} URLs]")

            if text_parts:
                content_preview = " ".join(text_parts)
                # Truncate long content for display
                if len(content_preview) > N_CHAR_PREVIEW:
                    content_preview = content_preview[: N_CHAR_PREVIEW - 3] + "..."
                return f"{base_str}\n  {llm_message.role}: {content_preview}"
            else:
                return f"{base_str}\n  {llm_message.role}: [no text content]"
        except Exception:
            # Fallback to base representation if LLM message conversion fails
            return base_str

    @staticmethod
    def events_to_messages(events: list["LLMConvertibleEvent"]) -> list[Message]:
        """Convert event stream to LLM message stream, handling multi-action batches"""
        # TODO: We should add extensive tests for this
        from openhands.sdk.event.llm_convertible import (
            ActionEvent,
            ObservationBaseEvent,
        )

        messages = []
        i = 0

        while i < len(events):
            event = events[i]

            if isinstance(event, ActionEvent):
                # Collect all ActionEvents from the same LLM response even
                # when their observations are interleaved.
                batch_events: list[ActionEvent] = [event]
                batch_observations: list[tuple[int, ObservationBaseEvent]] = []
                batch_call_ids = {event.tool_call_id}
                response_id = event.llm_response_id

                # Look ahead for related events
                j = i + 1
                while response_id and j < len(events):
                    candidate = events[j]
                    if isinstance(candidate, ActionEvent):
                        if candidate.llm_response_id != response_id:
                            break
                        batch_events.append(candidate)
                        batch_call_ids.add(candidate.tool_call_id)
                        j += 1
                        continue
                    if (
                        isinstance(candidate, ObservationBaseEvent)
                        and candidate.tool_call_id in batch_call_ids
                    ):
                        batch_observations.append((j, candidate))
                        j += 1
                        continue
                    else:
                        break

                # Create combined message for the response
                msg = _combine_action_events(batch_events)
                if messages and _can_merge_user_messages(messages[-1], msg):
                    messages[-1].content = list(messages[-1].content) + list(
                        msg.content
                    )
                else:
                    messages.append(msg)

                # Tool responses bind by call ID. Preserve the assistant's
                # declared call order even when a rejected call emitted its
                # error before a valid sibling completed execution.
                call_order = {
                    action.tool_call_id: rank
                    for rank, action in enumerate(batch_events)
                }
                batch_observations.sort(
                    key=lambda item: (call_order[item[1].tool_call_id], item[0])
                )
                messages.extend(
                    observation.to_llm_message()
                    for _, observation in batch_observations
                )
                i = j
            else:
                # Regular event - direct conversion
                msg = event.to_llm_message()
                if messages and _can_merge_user_messages(messages[-1], msg):
                    messages[-1].content = list(messages[-1].content) + list(
                        msg.content
                    )
                else:
                    messages.append(msg)
                i += 1

        return messages


def _is_plain_user_message(message: Message) -> bool:
    """A plain user turn with no tool-call metadata — safe to coalesce."""
    return (
        message.role == "user"
        and message.tool_calls is None
        and message.tool_call_id is None
        and message.name is None
    )


def _can_merge_user_messages(previous: Message, current: Message) -> bool:
    """Return whether two user messages can be safely sent as one LLM turn."""
    return _is_plain_user_message(previous) and _is_plain_user_message(current)


def _combine_action_events(events: list["ActionEvent"]) -> Message:
    """Combine multiple ActionEvents into single LLM message.

    We receive multiple ActionEvents per LLM message WHEN LLM returns
    multiple tool calls with parallel function calling.
    """
    if len(events) == 1:
        return events[0].to_llm_message()
    # Multi-action case - reconstruct original LLM response
    for e in events[1:]:
        assert len(e.thought) == 0, (
            "Expected empty thought for multi-action events after the first one"
        )

    return Message(
        role="assistant",
        content=events[0].thought,  # Shared thought content only in the first event
        tool_calls=[event.tool_call for event in events],
        reasoning_content=events[0].reasoning_content,  # Shared reasoning content
        thinking_blocks=events[0].thinking_blocks,  # Shared thinking blocks
        responses_reasoning_item=events[0].responses_reasoning_item,
        responses_output_items=events[0].responses_output_items,
    )
