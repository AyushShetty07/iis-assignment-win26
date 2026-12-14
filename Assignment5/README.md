# Setup (tested on Linux, Python 3.12, repository version 26.11.0)

On Windows, use WSL2 (Ubuntu) or the course environment. `xacro` comes with ROS.

    git clone https://github.com/cram2/cognitive_robot_abstract_machine.git cram
    cd cram
    for d in krrood krrood/krrood-* domain_models/* physics_simulators semantic_digital_twin; do
        [ -f $d/pyproject.toml ] && pip install --no-deps -e $d
    done
    pip install mujoco==4.0.1 matplotlib webcolors giskardpy_bullet_bindings

`--no-deps` skips third-party packages. pip install any module reported as missing
(or `pip install semantic_digital_twin` first to pull in most of them).

Run: `python sdt_pick_and_place.py` (scripted) or `python sdt_pick_and_place.py --gui`.
The assignment template uses an older API, so its snippets do not run unchanged on this version.

Headless tests (no window): pip install pytest, then: python -m pytest test_sdt.py -v
test_report.txt is the output of one run on Linux.
