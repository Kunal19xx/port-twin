"""CRN foundations: streams depend only on (seed, replication, name)."""
from port_twin.rng.streams import StreamFactory


def test_order_independent():
    a, b = StreamFactory(1), StreamFactory(1)
    a.stream("x"); a.stream("y")
    b.stream("y")
    assert a.fresh("y").random() == b.fresh("y").random()


def test_new_stream_does_not_shift_others():
    a, b = StreamFactory(1), StreamFactory(1)
    b.stream("brand_new")
    assert a.stream("demand.vessel.3").random() == b.stream("demand.vessel.3").random()


def test_replications_and_names_differ():
    assert StreamFactory(1, 0).fresh("x").random() != StreamFactory(1, 1).fresh("x").random()
    assert StreamFactory(1).fresh("x").random() != StreamFactory(1).fresh("y").random()
