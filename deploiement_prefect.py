"""deploiement_prefect.py : déploiements planifiés des flows Prefect.

Usage :
    prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
    python deploiement_prefect.py
"""

from prefect import serve

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    train_flow,
)

if __name__ == "__main__":
    serve(
        # Tous les jours à 02h00
        all_flow.to_deployment(
            name="ml-pipeline-all", cron="0 2 * * *", tags=["full-pipeline", "mlops"]
        ),
        # Entraînement tous les jours à 03h00
        train_flow.to_deployment(
            name="ml-pipeline-train", cron="0 3 * * *", tags=["training", "mlops"]
        ),
        # Sans planification : lancement manuel
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
    )
