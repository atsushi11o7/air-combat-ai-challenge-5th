import numpy as np

from acac.agents import obs_spec


def test_feature_names_are_unique():
    for spec in obs_spec.TOKENS:
        assert len(set(spec.features)) == spec.dim, spec.name


def test_observation_space_matches_token_specs():
    space = obs_spec.observation_space()
    for spec in obs_spec.TOKENS:
        assert space["tokens"][spec.name].shape == (spec.max_count, spec.dim)
        assert space["masks"][spec.name].shape == (spec.max_count,)


def test_observation_space_accepts_empty_observation():
    space = obs_spec.observation_space()
    obs = {
        "tokens": {
            s.name: np.zeros((s.max_count, s.dim), dtype=obs_spec.FLOAT) for s in obs_spec.TOKENS
        },
        "masks": {s.name: np.zeros(s.max_count, dtype=bool) for s in obs_spec.TOKENS},
        "legal_target": np.zeros((obs_spec.NUM_FIGHTERS, obs_spec.NUM_TARGETS), dtype=bool),
        "fighter_valid": np.zeros(obs_spec.NUM_FIGHTERS, dtype=bool),
        "target_in_range": np.ones((obs_spec.NUM_FIGHTERS, obs_spec.NUM_TARGETS), dtype=bool),
    }
    assert space.contains(obs)
    # dtype が違えば受理されない(float64 の混入を検出する)
    obs["tokens"]["global"] = obs["tokens"]["global"].astype(np.float64)
    assert not space.contains(obs)
