import inspect


def subset_for(func: callable, d: dict, strict: bool = False):
    """filters args list for function"""
    params = inspect.signature(func).parameters
    unknown = set(d) - set(params)
    if strict and unknown:
        raise ValueError(f"Unknown arguments: {unknown}")
    return {k: v for k, v in d.items() if k in params}
