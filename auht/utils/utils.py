import inspect


# filter the simulation dictionary to only include keys that are valid parameters for the function, keep simulation parameters in one place, and avoid passing unknown parameters to the function
def subset_for(func, d, strict=False):
    params = inspect.signature(func).parameters
    unknown = set(d) - set(params)
    if strict and unknown:
        raise ValueError(f"Unknown arguments: {unknown}")
    return {k: v for k, v in d.items() if k in params}
