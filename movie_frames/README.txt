Movie frames: sheared arcade -> reconnection -> flux-rope ejection (MHD_codeV1.14)

frame_0000.png ... frame_0054.png   1920 x 864, made with plot_fieldlines.py
    (its first version, commit e2b0d36: git show e2b0d36:plot_fieldlines.py; the current one draws
    the reconnected lines, the flux rope and a 2D Jz panel, see ../movie_frames_recon)
frames.txt                          frame -> record, step, time, shear, source run
preview.gif                         full-size animated preview (256-colour palette shared by all frames)

To stitch them into an MP4 (needs ffmpeg, e.g. "brew install ffmpeg"):
    ffmpeg -framerate 8 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p eruption.mp4

Frame spacing: every 2000 steps (~32.5 time units) up to t = 1072 (shearing phase), then
every 1000 steps (~14.9 time units) to t = 1384 (resistive phase), so the eruption gets
more frames.

Plot settings (fixed for all frames):
    python plot_fieldlines.py <records> --zmax 11 --drho-max 1.0 --jmax 13   (J colormap: YlOrBr)
    (defaults otherwise: |x| <= 5, y <= 12, footpoints 0.2-2.8, reference record V1.14_n1).
    The grey lines on the floor (the bottom boundary) are carried by the shear flow: the lines that
    lay at z = z0 at t = 0 are at z0 + D(x) (the red curve is z0 = 0).
    The density change saturates at +100%: late in the run, compressed gas in the trailing
    current sheet near the top of the window reaches up to ~20x its initial density.

Run (MHD_codeV1.14.py, these settings differ from the file's defaults):
    grid 65 x 110 with axis refinement: dxAXIS = 0.004, rAXIS = 1.05 (176 x 175 points)
    semiLOG = True, cfl = 6.25 (dt = 0.0162; 0.0149 after the restart at t = 1072), cmaxEVERY = 10
    viscCOEF1 = 1/150 with the near-bottom smoothing (visc2LOG = True)
    rhoBOTLOG = True, cornerLOG = True
    shear: ramp up over 50, full speed to t = 980, slowing to zero over 980-1080 (shear 10.05)
    resistivity: 0 until t = 1080, then rising linearly to resiCOEF = 1e-3 at t = 1180
    rhoDIFF = 1e-3, rhoFLOOR = 0.01
  Frames up to t = 1072 come from a run on the same grid with the same settings except
  resiCOEF = 1e-4 (no resistivity before t = 1080 either way) and no mass diffusion or floor.
  That run was restarted from step 66001 (t = 1072) with the settings above; the restarted run
  fails at t = 1399.4 in the thin, fast wake high above the flux rope, so the frames stop at
  t = 1384.
