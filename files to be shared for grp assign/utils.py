"""Small helpers shared by the Assignment 3A scripts."""


def to_pair(v):
    """Turn an int into an (h, w) pair; leave tuples/lists as a tuple."""
    return (v, v) if isinstance(v, int) else tuple(v)


def conv_out_size(n, k, stride, padding):
    """Output size of one spatial dimension (no dilation), see Question 2."""
    return (n + 2 * padding - k) // stride + 1
