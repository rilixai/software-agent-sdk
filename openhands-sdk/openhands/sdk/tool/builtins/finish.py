from collections.abc import Sequence
from typing import TYPE_CHECKING, Self

from pydantic import Field
from rich.text import Text

from openhands.sdk.tool.tool import (
    Action,
    Observation,
    ToolAnnotations,
    ToolDefinition,
    ToolExecutor,
)


if TYPE_CHECKING:
    from openhands.sdk.conversation.base import BaseConversation
    from openhands.sdk.conversation.state import ConversationState


class FinishAction(Action):
    message: str = Field(
        description=(
            "Final response sent to the user. Follow the task's content and format "
            "requirements, including any restrictions on summaries or wording."
        )
    )

    @property
    def visualize(self) -> Text:
        """Return Rich Text representation of this action."""
        content = Text()
        content.append("Finish with message:\n", style="bold blue")
        content.append(self.message)
        return content


class FinishObservation(Observation):
    """
    Observation returned after finishing a task.
    The FinishAction itself contains the message sent to the user so no
    extra fields are needed here.
    """

    @property
    def visualize(self) -> Text:
        """Return an empty Text representation since the message is in the action."""
        return Text()


TOOL_DESCRIPTION = """Signals the completion of the current task or conversation.

Use this tool when:
- You have successfully completed the user's requested task
- You cannot proceed further due to technical limitations or missing information

The message is the final user-facing response, not an internal action summary.
Before sending it, check the active response requirements from the full
conversation: required findings, exact names or labels, ordering, list structure,
length limits, and prohibited content. Preserve required wording and canonical
product names rather than abbreviating them. If a numbered history is requested,
keep the requested units and chronological entries instead of grouping them into
one summary. Include requested findings established on earlier turns when closing
the overall task, unless the user asks for only the latest result.

Task-specific response instructions take precedence over the default below.
For example, a one-sentence confirmation with no recap must not list actions.
When the response is unrestricted, briefly summarize the outcome and include
relevant next steps, limitations, or follow-up questions. If information is
missing, ask the focused question needed to continue rather than claiming success.
"""


class FinishExecutor(ToolExecutor):
    def __call__(
        self,
        action: FinishAction,
        conversation: "BaseConversation | None" = None,  # noqa: ARG002
    ) -> FinishObservation:
        return FinishObservation.from_text(text=action.message)


class FinishTool(ToolDefinition[FinishAction, FinishObservation]):
    """Tool for signaling the completion of a task or conversation."""

    @classmethod
    def create(
        cls,
        conv_state: "ConversationState | None" = None,  # noqa: ARG003
        **params,
    ) -> Sequence[Self]:
        """Create FinishTool instance.

        Args:
            conv_state: Optional conversation state (not used by FinishTool).
            **params: Additional parameters (none supported).

        Returns:
            A sequence containing a single FinishTool instance.

        Raises:
            ValueError: If any parameters are provided.
        """
        if params:
            raise ValueError("FinishTool doesn't accept parameters")
        return [
            cls(
                action_type=FinishAction,
                observation_type=FinishObservation,
                description=TOOL_DESCRIPTION,
                executor=FinishExecutor(),
                annotations=ToolAnnotations(
                    title="finish",
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
            )
        ]
