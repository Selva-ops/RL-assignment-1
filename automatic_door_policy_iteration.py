from __future__ import annotations


class AutomaticDoorMDP:
    def __init__(self) -> None:
        self.states = [
            "no_person",
            "person_approaching",
            "person_at_door",
            "person_passing",
        ]
        self.actions = ["open", "stay_closed", "wait"]
        self.gamma = 0.9

        # Transition model:
        # P(next_state, reward | state, action)
        self.transitions = {
            "no_person": {
                "open": [
                    ("no_person", -4.0, 0.7),
                    ("person_approaching", -4.0, 0.3),
                ],
                "stay_closed": [
                    ("no_person", 2.0, 0.7),
                    ("person_approaching", 2.0, 0.3),
                ],
                "wait": [
                    ("no_person", 1.0, 0.7),
                    ("person_approaching", 1.0, 0.3),
                ],
            },
            "person_approaching": {
                "open": [
                    ("person_at_door", 8.0, 0.6),
                    ("no_person", 2.0, 0.4),
                ],
                "stay_closed": [
                    ("person_at_door", -3.0, 0.6),
                    ("no_person", 2.0, 0.4),
                ],
                "wait": [
                    ("person_at_door", 3.0, 0.7),
                    ("no_person", 1.0, 0.3),
                ],
            },
            "person_at_door": {
                "open": [
                    ("person_passing", 10.0, 0.9),
                    ("person_at_door", 7.0, 0.1),
                ],
                "stay_closed": [
                    ("person_at_door", -10.0, 0.8),
                    ("no_person", -6.0, 0.2),
                ],
                "wait": [
                    ("person_passing", 5.0, 0.5),
                    ("person_at_door", -2.0, 0.5),
                ],
            },
            "person_passing": {
                "open": [
                    ("no_person", 6.0, 0.8),
                    ("person_passing", 3.0, 0.2),
                ],
                "stay_closed": [
                    ("no_person", -8.0, 0.8),
                    ("person_passing", -5.0, 0.2),
                ],
                "wait": [
                    ("no_person", 2.0, 0.8),
                    ("person_passing", 1.0, 0.2),
                ],
            },
        }

    def expected_return(self, state: str, action: str, values: dict[str, float]) -> float:
        total = 0.0
        for next_state, reward, probability in self.transitions[state][action]:
            total += probability * (reward + self.gamma * values[next_state])
        return total


def policy_evaluation(
    mdp: AutomaticDoorMDP,
    policy: dict[str, str],
    theta: float = 1e-6,
) -> dict[str, float]:
    values = {state: 0.0 for state in mdp.states}

    while True:
        delta = 0.0
        for state in mdp.states:
            old_value = values[state]
            action = policy[state]
            values[state] = mdp.expected_return(state, action, values)
            delta = max(delta, abs(old_value - values[state]))
        if delta < theta:
            break

    return values


def policy_iteration(mdp: AutomaticDoorMDP) -> tuple[dict[str, str], dict[str, float]]:
    policy = {state: "wait" for state in mdp.states}

    while True:
        values = policy_evaluation(mdp, policy)
        policy_stable = True

        for state in mdp.states:
            old_action = policy[state]
            action_returns = {
                action: mdp.expected_return(state, action, values)
                for action in mdp.actions
            }
            best_action = max(action_returns, key=action_returns.get)
            policy[state] = best_action

            if best_action != old_action:
                policy_stable = False

        if policy_stable:
            return policy, values


def main() -> None:
    mdp = AutomaticDoorMDP()
    policy, values = policy_iteration(mdp)

    print("Optimal Policy for the Automatic Door")
    print("-" * 42)
    for state in mdp.states:
        print(f"{state:20s} -> {policy[state]}")

    print("\nState Values")
    print("-" * 42)
    for state in mdp.states:
        print(f"{state:20s} : {values[state]:.3f}")


if __name__ == "__main__":
    main()
