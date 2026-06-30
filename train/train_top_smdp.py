from envs.protocol_env import ProtocolEnv
from policies.top_port_manager import DiscreteTopPortManager, top_state_to_tensor


def main() -> None:
    env = ProtocolEnv()
    state = env.get_top_state()
    features = top_state_to_tensor(state, env.config)
    policy = DiscreteTopPortManager(env.config, input_dim=features.size)
    output = policy(features)
    action = policy.greedy_action(output)
    print(f"top smoke action duration={action.duration} shape={action.port_indices.shape}")


if __name__ == "__main__":
    main()
