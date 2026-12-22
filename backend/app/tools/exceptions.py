class ToolError(Exception):
    """Base exception for all tool runtime errors."""


class ToolRegistrationError(ToolError):
    """Raised when tool registration fails."""


class ToolNotFoundError(ToolError):
    """Raised when a requested tool does not exist."""


class ToolValidationError(ToolError):
    """Raised when tool input validation fails."""


class ToolPermissionError(ToolError):
    """Raised when tool execution is not authorized."""


class ToolExecutionError(ToolError):
    """Raised when a tool execution fails."""


class ToolTimeoutError(ToolExecutionError):
    """Raised when tool execution exceeds its timeout."""


class ToolLimitExceededError(ToolExecutionError):
    """Raised when the execution call limit is exceeded."""
