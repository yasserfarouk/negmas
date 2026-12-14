from __future__ import annotations

from negmas.sao import AspirationNegotiator, SAOController


def test_controller_default_params_are_not_changed_by_create_negotiator():
    """Arguments given to one negotiator must not leak into the next ones."""
    defaults = {"max_aspiration": 0.9}
    c = SAOController(
        default_negotiator_type=AspirationNegotiator, default_negotiator_params=defaults
    )
    first = c.create_negotiator(id="first", name="first", max_aspiration=0.5)
    second = c.create_negotiator()
    third = c.create_negotiator()
    assert first.id == "first"
    assert second.id != "first" and third.id != "first"
    assert len({first.id, second.id, third.id}) == 3
    assert set(c.negotiators) == {first.id, second.id, third.id}
    assert defaults == {"max_aspiration": 0.9}
