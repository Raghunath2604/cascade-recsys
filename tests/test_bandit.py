import numpy as np

from src.bandit import ThompsonBandit
from src.utils import load_config

CFG = load_config("configs/config.yaml")["bandit"]


def make(seed=0, **kw):
    return ThompsonBandit({**CFG, **kw}, seed)


def test_default_prior_is_on_a_realistic_ctr_scale():
    b = make()
    a, bb = b.posterior(1, 5)
    assert a / (a + bb) < 0.05                                   # not the naive Beta(1,1) mean of 0.5


def test_posterior_matches_hierarchical_beta_bernoulli_update():
    b = make(prior_strength=10.0, default_prior=[1.0, 1.0], cat_shrinkage=10.0)
    a0, b0 = b.posterior(1, 5)
    assert abs(a0 - 5.0) < 1e-9 and abs(b0 - 5.0) < 1e-9          # g = 0.5 -> prior Beta(5, 5)
    b.state.record_impressions([1] * 8, [5] * 8)
    for _ in range(3):
        b.state.record_click(1, 5)
    g = (3 + 1.0) / (8 + 2.0)                                      # global CTR with its prior
    m = (3 + 10.0 * g) / (8 + 10.0)                                # category CTR shrunk toward g
    a, bb = b.posterior(1, 5)
    assert abs(a - (10 * m + 3)) < 1e-9 and abs(bb - (10 * (1 - m) + 5)) < 1e-9


def test_thompson_sampling_concentrates_on_better_arm():
    rng = np.random.default_rng(0)
    b = make(prior_strength=2.0, default_prior=[1.0, 19.0])
    true = {1: 0.02, 2: 0.10}
    pulls = {1: 0, 2: 0}
    for _ in range(3000):
        theta = b.sample([1, 2], [-1, -1])
        arm = [1, 2][int(np.argmax(theta))]
        pulls[arm] += 1
        b.state.record_impressions([arm], [-1])
        if rng.random() < true[arm]:
            b.state.record_click(arm, -1)
    assert pulls[2] > 5 * pulls[1]


def test_new_item_inherits_category_prior():
    b = make(prior_strength=20.0, cat_shrinkage=50.0)
    b.state.record_impressions([9] * 300, [3] * 300)
    for _ in range(60):
        b.state.record_click(9, 3)                                 # category 3 clicks at 20%
    b.state.record_impressions([10] * 3000, [4] * 3000)            # category 4: lots of traffic, no clicks
    hot, cold_cat = b.posterior(777, 3), b.posterior(778, 4)
    assert hot[0] / sum(hot) > 3 * cold_cat[0] / sum(cold_cat)


def test_slate_has_no_duplicates_places_explore_slots_and_only_explores_from_pool():
    b = make(min_impressions=50)
    ids = list(range(100, 160))
    cats = [i % 5 for i in ids]
    cold = [i % 4 == 0 for i in ids]
    for _ in range(50):
        slate = b.compose_slate(ids, cats, cold, 10, True)
        got = [s["item_id"] for s in slate]
        assert len(got) == len(set(got)) == 10
        for pos in (3, 7):
            assert slate[pos]["source"] == "explore"
        assert sum(s["source"] == "explore" for s in slate) == 2
        explored = {s["item_id"] for s in slate if s["source"] == "explore"}
        assert [s["item_id"] for s in slate if s["source"] == "exploit"] == [i for i in ids if i not in explored][:8]


def test_explore_off_returns_pure_ranker_order():
    b = make()
    ids = list(range(50))
    slate = b.compose_slate(ids, [0] * 50, [True] * 50, 10, explore=False)
    assert [s["item_id"] for s in slate] == ids[:10] and all(s["source"] == "exploit" for s in slate)


def test_certain_items_are_not_explored():
    b = make(min_impressions=5)
    ids = list(range(30))
    b.state.record_impressions(ids * 6, [0] * (30 * 6))           # everyone has 6 impressions
    slate = b.compose_slate(ids, [0] * 30, [False] * 30, 10, True)  # none cold, none uncertain
    assert all(s["source"] == "exploit" for s in slate)


def test_redis_bandit_unreachable_falls_back_to_memory(monkeypatch):
    from src.bandit import BanditState, make_bandit_state

    monkeypatch.setenv("BANDIT_BACKEND", "redis")
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    st = make_bandit_state({**CFG, "state_backend": "redis"})
    assert isinstance(st, BanditState)
    st.record_impressions([42], [7])
    st.record_click(42, 7)
    assert st.get(42) == (1, 1)


def test_bandit_state_atomic_save_and_reload(tmp_path):
    from src.bandit import BanditState

    path = tmp_path / "bandit_state.json"
    s1 = BanditState()
    s1.record_impressions([10, 10, 20], [1, 1, 2])
    s1.record_click(10, 1)
    s1.save(path)
    s2 = BanditState()
    s2.load(path)
    assert s2.get(10) == (2, 1) and s2.get(20) == (1, 0)
    assert s2.cat_rates_many([1, 2, -1], 1.0, 99.0, 200.0)[0] > 0
