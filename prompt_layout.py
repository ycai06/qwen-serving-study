"""Two prompt layouts with identical information and a different shared prefix."""


def render(module, question, request_id, optimized=True):
    """Place the changing request ID after the stable source when optimized."""
    instruction = "Read the Python module and return only the integer requested."
    metadata = f"Request identifier: {request_id}"
    parts = [instruction, module, metadata] if optimized else [metadata, instruction, module]
    return "\n".join([*parts, question])
