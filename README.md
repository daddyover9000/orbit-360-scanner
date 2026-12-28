# Orbit 360 scanner — adaptive phone capture

Research prototype for generating scaled 3D meshes from ordinary phone images. Goal: use a calibrated known-size reference object (or optional printable paper) and guide the phone around an object automatically; choose additional photos according to actual coverage and uncertainty, not a universal fixed shot count. Aim for reliably measured geometry without falsely certifying unseen detail.

## Current evidence
- Calibrated synthetic simple cylinder exterior error ~0.7%; measured-box reference simulation ~0.22%. Other exterior cohorts passed 1% targets; through-bore throats within 0.54%.
- Stepped holes, blind pockets and internal dimensions remain unreliable. Physical phone testing and calibration are pending; this prototype is **not certified for measurement or printing**.
- Thirteen guided capture stations, STL/GLB export and checks for movement/resolution changes were exercised in simulations; 112 stationary replay checks across 12 simulated fixtures had no false rejects.
- Initial manual field protocol uses a rigid measured reference box and matte object on a plain table; 16 landscape photos, alternating higher and lower angles, fixed lens and both objects visible. Adaptive capture aims to reduce this count. A single photo cannot reveal hidden geometry reliably without assumptions.

Lessons from open-source projects and their reported failures: [OpenScan uneven turntable spacing](https://github.com/OpenScanEu/OpenScan/issues/23), [COLMAP](https://colmap.github.io/), [Meshroom](https://github.com/alicevision/meshroom), and [OpenCV ChArUco calibration](https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html). Estimate camera poses from reliable reference features, checkpoint progress, reject inadequate coverage or shiny/transparent surfaces, require physical validation. No personal photos are included.
