# -*- coding: utf-8 -*-
"""Lamp ID matching (LAM-Net) followed by PnP pose estimation."""
from px_vice_model_bag import px_vice
from pnp_vice_bag import pnp_vice

VERBOSE = False


def px_pnp_vice(imgpoints, imgseg, s, tf, rvec_guess, tvec_guess):
    """
    Match unordered lamp detections to known IDs, then solve PnP.

    ``imgseg``, ``s`` and ``tf`` are kept for call-site compatibility.
    Returns (result_pnp, rvec, tvec, vio_ok).
    """
    b_vio_ok = False
    rvec = tvec = None
    n = len(imgpoints)
    if VERBOSE:
        print("[px_pnp_vice] n={}".format(n))

    if n != 8:
        return [0, 0, 0, 0, 0, 0, 0], rvec, tvec, b_vio_ok

    imgpoints, index, b_error = px_vice(imgpoints)
    if b_error:
        return [0, 0, 0, 0, 0, 0, 0], rvec, tvec, b_vio_ok

    result_pnp, b_project_err, rvec, tvec = pnp_vice(imgpoints, rvec_guess, tvec_guess)
    if not b_project_err:
        result_pnp.append(3)
        b_vio_ok = True
        return result_pnp, rvec, tvec, b_vio_ok
    return [0, 0, 0, 0, 0, 0, 3], rvec, tvec, b_vio_ok
