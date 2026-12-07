"""Numerical regression checks for course GAE and online DAPG."""
import numpy as np
import torch

from mc_rl.ppo import compute_gae, ppo_loss


def test_gae_isolates_episodes_and_bootstraps_truncation_once():
    # First episode ends by timeout. The collector has already folded gamma * V(final_obs) into r.
    rewards = [1., 2. + .9 * 5., 3., 4.]
    values = [1., 2., 3., 4.]
    dones = [False, True, False, False]
    def evaluate(v, r=rewards):
        return compute_gae(r, v, dones, last_value=7., gamma=.9, lam=.8)
    adv, ret = evaluate(values)
    changed, _ = evaluate([1., 1000000., 3., 4.])
    np.testing.assert_array_equal(changed[2:], adv[2:])
    reversed_change, _ = evaluate([1., 2., -1000000., 4.], rewards[:2] + [900., 4.])
    np.testing.assert_array_equal(reversed_change[:2], adv[:2])
    np.testing.assert_allclose(ret[1], 6.5)
    _, terminal = evaluate(values, [1., 2., 3., 4.])
    assert terminal[1] == 2.
    print("suffix advantage difference", (changed - adv)[2:], "prefix difference",
          (reversed_change - adv)[:2], "timeout/death returns", ret[1], terminal[1])


def update(labels, coef, count=2):
    # Deterministic actor parameters, distinct states and legal action sets.
    actor = torch.tensor([[.6, -.2, .1], [.1, .8, -.4]], requires_grad=True)
    x = torch.tensor([[1., .5], [.2, 1.]])[:count]
    mask = torch.tensor([[True, True, False], [False, True, True]])[:count]
    logits = (x @ actor).masked_fill(~mask, -torch.inf)
    actions = torch.tensor([0, 2])[:count]
    old = logits.detach().log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    v = torch.zeros(count, requires_grad=True)
    loss, stats = ppo_loss(logits, v, mask, actions, old, torch.tensor([1., -1.])[:count],
                           torch.ones(count), torch.tensor(labels), .2, .5, .01, coef)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(actor.grad).all() and torch.isfinite(v.grad).all()
    assert all(np.isfinite(list(stats.values())))
    return loss.item(), stats, actor.grad.clone()


def test_single_sample_masked_entropy_and_gradient():
    loss, stats, grad = update([1], .5, count=1)
    expected = torch.distributions.Categorical(logits=torch.tensor([.65, .2])).entropy().item()
    np.testing.assert_allclose(stats["entropy"], expected, rtol=1e-6)
    assert stats["pg_loss"] == -1 and grad.norm() > 0
    assert (grad[:, 2] == 0).all()
    print("singleton", loss, "entropy", stats["entropy"], "actor gradient", grad.norm().item())


def test_absent_and_illegal_labels_preserve_ppo_gradient():
    base_loss, _, expected = update([-1, -1], 0)
    for labels, n_invalid in [([-1, -1], 0), ([2, 99], 2)]:
        loss, stats, grad = update(labels, .5)
        assert stats["bc_loss"] == 0 and stats["bc_invalid"] == n_invalid
        assert base_loss == loss and grad.norm() > 0
        torch.testing.assert_close(grad, expected, atol=0, rtol=0)
        print("labels", labels, "aux", stats["bc_loss"], "actor gradient", grad.norm().item())


def test_valid_teacher_changes_actor_gradient_by_scaled_ce():
    # Row 2 is intentionally illegal. Check both the exclusion and the class gradient analytically.
    loss0, _, grad0 = update([1, 0], 0)
    loss1, stats, grad1 = update([1, 0], .5)
    prob = torch.tensor([.65, .2]).softmax(0)[0]
    expected = .5 * torch.outer(torch.tensor([1., .5]), torch.stack((prob, -prob, prob * 0)))
    torch.testing.assert_close(grad1 - grad0, expected)
    assert stats["bc_invalid"] == 1 and stats["bc_loss"] > 0
    np.testing.assert_allclose(loss1 - loss0, .5 * stats["bc_loss"], rtol=1e-5)
    print("valid teacher aux", stats["bc_loss"], "actor gradient difference", (grad1 - grad0).norm().item())
