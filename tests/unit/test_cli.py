from port_twin.cli import build_parser


def test_run_command_parses_compound():
    a = build_parser().parse_args(["run", "--config", "b.yaml", "--scenario", "x.yaml", "--scenario", "y.yaml", "--reps", "30"])
    assert a.scenario == ["x.yaml", "y.yaml"] and a.reps == 30
