"""Unit tests for lightweight pure-NumPy ActionPolicyNN."""

from __future__ import annotations

from pathlib import Path

from core.autonomous import ActionPolicyNN, Hotspot, ScreenNode, extract_hotspot_features


def test_action_policy_nn_learns_to_prefer_cross_screen_over_self_loop(tmp_path: Path):
    nn = ActionPolicyNN(hidden_dim=12, learning_rate=0.15, seed=42)
    node = ScreenNode(screen_id="enter_show_hub", screen_type="stage_select")

    good_hs = Hotspot(
        hotspot_id="hs_good",
        box_norm=[0.35, 0.86, 0.43, 0.98],
        label="Resource",
        semantic_role="nav",
        risk_level="safe",
        source="vlm",
    )
    bad_hs = Hotspot(
        hotspot_id="hs_bad",
        box_norm=[0.10, 0.70, 0.14, 0.75],
        label="red_dot_9",
        semantic_role="unknown",
        risk_level="safe",
        source="red_dot",
    )

    x_good = extract_hotspot_features(good_hs, node, in_whitelist=True)
    x_bad = extract_hotspot_features(bad_hs, node, self_loop_count=3)

    for _ in range(40):
        nn.update(x_good, reward=1.0)
        nn.update(x_bad, reward=0.0)

    assert nn.predict(x_good) > 0.85
    assert nn.predict(x_bad) < 0.15

    weights_path = tmp_path / "action_policy_nn.json"
    nn.save(weights_path)
    loaded = ActionPolicyNN.load(weights_path)
    assert loaded.updates == 80
    assert abs(loaded.predict(x_good) - nn.predict(x_good)) < 1e-6
