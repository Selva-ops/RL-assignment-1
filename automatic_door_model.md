# Automatic Door RL Model Using Policy Iteration

## 1. Problem Setup

We model the automatic door as a **Markov Decision Process (MDP)**.

### States
- `no_person`: Nobody is near the door.
- `person_approaching`: A person is walking toward the door.
- `person_at_door`: A person has reached the door and may need it to open.
- `person_passing`: A person is currently going through the doorway.

### Actions
- `open`: Open the door immediately.
- `stay_closed`: Keep the door closed.
- `wait`: Delay the decision briefly and observe again.

## 2. Reward Design

The reward function balances:
- **Safety and convenience**: opening when a person is at the door should be highly rewarded.
- **Energy efficiency**: opening with nobody nearby should be penalized.
- **Smooth traffic flow**: keeping the door open while someone is passing is rewarded.
- **Poor service or collision risk**: keeping the door closed when a person needs access is strongly penalized.

Examples:
- Opening in `person_at_door` gives a high reward.
- Staying closed in `no_person` gives a positive reward.
- Staying closed in `person_at_door` gives a large negative reward.

## 3. Transition Model

The environment is stochastic:
- From `no_person`, there is still some chance that a person starts approaching.
- From `person_approaching`, the person may either arrive at the door or leave.
- From `person_at_door`, opening usually moves the system to `person_passing`.
- From `person_passing`, the system usually returns to `no_person`.

These probabilities are encoded directly in the Python file.

## 4. Policy Iteration Algorithm

Policy Iteration has two repeated steps:

1. **Policy Evaluation**
   Compute the value of each state under the current policy.

2. **Policy Improvement**
   For each state, choose the action with the highest expected return.

The process stops when the policy no longer changes.

## 5. Resulting Optimal Policy

From the implemented reward and transition design, the optimal policy is:

- `no_person -> stay_closed`
- `person_approaching -> open`
- `person_at_door -> open`
- `person_passing -> open`

## 6. Interpretation

This policy means:
- The door saves energy when nobody is present.
- It opens proactively when someone is approaching.
- It definitely opens when a person is at the door.
- It stays open while the person is passing through.

## 7. Implementation File

The full implementation is in:
- `automatic_door_policy_iteration.py`
