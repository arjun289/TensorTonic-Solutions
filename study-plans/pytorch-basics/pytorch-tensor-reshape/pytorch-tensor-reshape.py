import torch

def reshape_tensor(x, op):
    """
    Returns: list
    """
    match op:
        case "flatten":
            return x.flatten()
        case "squeeze":
            return x.squeeze()
        case "transpose":
            return x.transpose(0,1)
        case _:
            return "unsupported"