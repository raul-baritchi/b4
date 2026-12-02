# Step 09 - Embodied Robotics Sandbox (Contradictory Commands, VOR Babbling & Collision Freeze)

This step demonstrates how B4's uniform dyadic integer neurons, `CassiniBridge`, and `BasalGangliaV1` control physical robotic joints at `1000 Hz` without proprietary motion controllers or hardcoded inverse kinematics:

1. **Cell-Level Co-Contraction + `ACC -> STN` Conflict Freeze (`S9.2`)**: Equal opposing motor commands (`+LEFT` and `+RIGHT`) cancel cleanly (`v_pos - v_neg = 0`, Weber-Fechner stiffening) while `ACC` triggers `STN Hyperdirect Stop` in `1 ms` - preventing chattering or crashing into an obstacle between two targets. Once evidence breaks the tie, `BG D1-Go` commits cleanly to the winning action.
2. **Self-Supervised Motor Babbling / VOR Calibration (`S9.3`)**: An inertial joint explores push/pull actions, observes retinal target displacement, and learns closed-loop visual centering via `CassiniBridge` with **zero hardcoded Jacobian or inverse kinematics**.
3. **Predictive Collision Emergency Brake (`S9.4`)**: Comparing motor efference copy against actual encoder velocity fires bipolar `E+` surprise on an unexpected obstacle jam, engaging `STN` freeze and clamping torque to `0` within `<= 3 ms` to protect actuators.
4. **Open Low-Level Bus Ready**: Designed to connect directly to open serial/CAN actuators (Feetech STS3215, Dynamixel XL330, SimpleFOC, ODrive, VESC) or a 2-DOF Pan-Tilt neck beneath the sculpted B4 stereo head.

## Build & Verify
```bat
build.bat
```
Expected: `0` warnings and `4 / 4 PASSED`.
