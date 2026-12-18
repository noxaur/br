# Perspective camera shift

Append `shift X Y` after vertical FOV. Positive values move the window right and up, so features move left and down.
Units are frame widths and heights. Zero shift preserves the original image.

Blender shift depends on sensor fit. With Auto fit, Shift X 0.25 becomes 0.25 at 48×32 and 0.375 at 32×48.
Copying the socket value directly breaks portrait framing. See [framing controls](../tests/camera_shift.py).
