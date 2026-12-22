2D movie frames: Jz (colour) and field lines (contours of psi), same run as ../movie_frames

frame_0000.png ... frame_0054.png   1800 x 900, made with plot_jz_psi.py
                                    left: close-up |x| <= 5, y <= 10 (current sheet, reconnection)
                                    right: wide view |x| <= 12, y <= 30 (flux-rope ejection; the
                                    dashed box is the close-up)
frames.txt                          frame -> record, step, time, shear, resistivity
preview.gif                         full-size animated preview (256-colour palette shared by all frames)

Fixed for all frames: Jz colour range -12..0 with the YlOrBr colormap (pale yellow = no current,
dark brown = -12 or stronger), and 60 psi contours at fixed values of psi on the bottom boundary
(which never changes), so each contour is the field line through a fixed footpoint.

Made with:
    python plot_jz_psi.py <the records listed in frames.txt, in order> --numbered --outdir movie_frames_2D

To stitch them into an MP4 (needs ffmpeg, e.g. "brew install ffmpeg"):
    ffmpeg -framerate 8 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p eruption_2D.mp4

Run details and frame spacing: see ../movie_frames/README.txt.
