import os
import numpy as np
import pandas as pd


def generate_ecommerce_shipping_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    warehouse_block = rng.choice(["A", "B", "C", "D", "F"], size=n_samples, p=[0.17, 0.17, 0.17, 0.17, 0.32])
    mode_of_shipment = rng.choice(["Ship", "Flight", "Road"], size=n_samples, p=[0.68, 0.16, 0.16])
    customer_care_calls = rng.integers(2, 8, size=n_samples)
    customer_rating = rng.integers(1, 6, size=n_samples)
    cost_of_the_product = rng.integers(95, 311, size=n_samples)
    prior_purchases = rng.integers(2, 11, size=n_samples)
    product_importance = rng.choice(["low", "medium", "high"], size=n_samples, p=[0.48, 0.43, 0.09])
    gender = rng.choice(["F", "M"], size=n_samples)
    discount_offered = rng.integers(1, 66, size=n_samples)
    weight_in_gms = rng.integers(1000, 7800, size=n_samples)

    risk_score = np.zeros(n_samples, dtype=float)
    risk_score += np.where(discount_offered > 15, 2.2, -0.6)
    risk_score += np.where(weight_in_gms < 4200, 0.7, -0.3)
    risk_score += np.where(customer_care_calls >= 5, 0.6, -0.2)
    risk_score += np.where(mode_of_shipment == "Ship", 0.35, -0.15)
    risk_score += np.where(product_importance == "high", 0.25, 0.0)
    risk_score += rng.normal(0, 0.65, size=n_samples)

    prob_delay = 1 / (1 + np.exp(-risk_score))
    delayed = (prob_delay >= 0.5).astype(int)

    df = pd.DataFrame(
        {
            "warehouse_block": warehouse_block,
            "mode_of_shipment": mode_of_shipment,
            "customer_care_calls": customer_care_calls,
            "customer_rating": customer_rating,
            "cost_of_the_product": cost_of_the_product,
            "prior_purchases": prior_purchases,
            "product_importance": product_importance,
            "gender": gender,
            "discount_offered": discount_offered,
            "weight_in_gms": weight_in_gms,
            "delayed": delayed,
        }
    )
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "ecommerce_shipping.csv")
    df = generate_ecommerce_shipping_dataset()
    df.to_csv(output_path, index=False)
    print(f"Dataset salvo com sucesso em '{output_path}' ({len(df)} registros).")
    print("Distribuição da variável-alvo (delayed):")
    print(df["delayed"].value_counts(normalize=True).round(3))
