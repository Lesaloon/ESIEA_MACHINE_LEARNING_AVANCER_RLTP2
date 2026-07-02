import argparse
import logging
from copy import deepcopy

import gymnasium as gym
import numpy as np


ENV_NAME = "Taxi-v4"
MODEL_PATH = "taxi_q_table.npy"
LOG_PATH = "training.log"


def setup_logging(log_path=LOG_PATH):
    logging.basicConfig(
        filename=log_path,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


def save_model(q_table, model_path=MODEL_PATH):
    q_table_to_save = deepcopy(q_table)
    np.save(model_path, q_table_to_save)
    print(f"Modele sauvegarde dans : {model_path}")


def load_model(model_path=MODEL_PATH):
    q_table = deepcopy(np.load(model_path))
    print(f"Modele charge depuis : {model_path}")
    return q_table


def run_dummy_taxi(max_steps=100):
    """Execute le taxi dummy de reference : actions aleatoires, aucun apprentissage."""
    env = gym.make(ENV_NAME, render_mode="ansi")
    state, info = env.reset()
    total_reward = 0

    print("=== Taxi dummy : politique aleatoire ===")
    for step in range(max_steps):
        action = env.action_space.sample()
        state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        print(env.render())
        print(f"Etape : {step + 1} | Action : {action} | Recompense : {reward}")

        if terminated or truncated:
            break

    print("Score total dummy :", total_reward)
    env.close()


def train_q_learning(
    episodes=12_000,
    max_steps=200,
    alpha=0.1,
    gamma=0.99,
    epsilon=1.0,
    min_epsilon=0.05,
    epsilon_decay=0.9995,
):
    """Entraine un agent Taxi avec l'algorithme Q-learning."""
    env = gym.make(ENV_NAME, render_mode="ansi")

    nb_states = env.observation_space.n
    nb_actions = env.action_space.n
    q_table = np.zeros((nb_states, nb_actions))
    rewards_history = []

    print("=== Entrainement Q-learning ===")
    print("Nombre d'etats :", nb_states)
    print("Nombre d'actions :", nb_actions)
    logging.info("Debut entrainement Q-learning")
    logging.info("Environnement=%s, etats=%s, actions=%s", ENV_NAME, nb_states, nb_actions)

    for episode in range(episodes):
        state, info = env.reset()
        total_reward = 0
        logging.info(
            "episode=%s initial_state=%s\n%s",
            episode + 1,
            state,
            env.render(),
        )

        for step in range(max_steps):
            old_state = state
            if np.random.random() < epsilon:
                action = env.action_space.sample()
                policy = "exploration"
            else:
                action = int(np.argmax(q_table[state]))
                policy = "exploitation"

            next_state, reward, terminated, truncated, info = env.step(action)

            best_next_action_value = np.max(q_table[next_state])
            current_value = q_table[state, action]

            q_table[state, action] = current_value + alpha * (
                reward + gamma * best_next_action_value - current_value
            )
            new_value = q_table[state, action]

            logging.info(
                "episode=%s step=%s state=%s action=%s policy=%s reward=%s "
                "next_state=%s old_q=%.6f new_q=%.6f total_reward=%s "
                "epsilon=%.6f terminated=%s truncated=%s\n%s",
                episode + 1,
                step + 1,
                old_state,
                action,
                policy,
                reward,
                next_state,
                current_value,
                new_value,
                total_reward + reward,
                epsilon,
                terminated,
                truncated,
                env.render(),
            )

            state = next_state
            total_reward += reward

            if terminated or truncated:
                break

        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        rewards_history.append(total_reward)

        if (episode + 1) % 1_000 == 0:
            mean_reward = np.mean(rewards_history[-1_000:])
            print(
                f"Episode {episode + 1:5d} | "
                f"recompense moyenne : {mean_reward:7.2f} | "
                f"epsilon : {epsilon:.3f}"
            )
            logging.info(
                "resume episode=%s recompense_moyenne_1000=%.6f epsilon=%.6f",
                episode + 1,
                mean_reward,
                epsilon,
            )

    env.close()
    logging.info("Fin entrainement Q-learning")
    return deepcopy(q_table), rewards_history


def evaluate_agent(q_table, episodes=3, max_steps=100):
    """Teste l'agent appris sans exploration : il choisit toujours la meilleure action."""
    q_table = deepcopy(q_table)
    env = gym.make(ENV_NAME, render_mode="ansi")

    action_names = {
        0: "bas",
        1: "haut",
        2: "droite",
        3: "gauche",
        4: "prendre passager",
        5: "deposer passager",
    }

    print("\n=== Evaluation du taxi appris ===")
    for episode in range(episodes):
        state, info = env.reset()
        total_reward = 0

        print(f"\n--- Course {episode + 1} ---")
        print(env.render())

        for step in range(max_steps):
            action = int(np.argmax(q_table[state]))
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            print(env.render())
            print(
                f"Etape : {step + 1} | "
                f"Action : {action} ({action_names[action]}) | "
                f"Recompense : {reward}"
            )

            if terminated or truncated:
                break

        print("Score total :", total_reward)

    env.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Taxi-v4 avec Q-learning")
    parser.add_argument(
        "--load-model",
        action="store_true",
        help="charge le modele sauvegarde au lieu de refaire l'entrainement",
    )
    parser.add_argument(
        "--model-path",
        default=MODEL_PATH,
        help=f"chemin du modele a sauvegarder/charger, defaut: {MODEL_PATH}",
    )
    parser.add_argument(
        "--log-path",
        default=LOG_PATH,
        help=f"chemin du fichier log, defaut: {LOG_PATH}",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_path)

    print("Analyse du taxi dummy :")
    print("- Le dummy choisit ses actions au hasard.")
    print("- Il ne memorise pas les resultats obtenus.")
    print("- Il tente souvent des pickup/dropoff invalides, donc il perd beaucoup de points.")
    print("- Le Q-learning corrige cela en apprenant la valeur de chaque action par etat.\n")

    if args.load_model:
        q_table = load_model(args.model_path)
    else:
        q_table, rewards_history = train_q_learning()
        save_model(q_table, args.model_path)
        print("\nRecompense moyenne sur les 100 derniers episodes :", np.mean(rewards_history[-100:]))
        print(f"Logs d'entrainement sauvegardes dans : {args.log_path}")

    evaluate_agent(q_table)


if __name__ == "__main__":
    main()
