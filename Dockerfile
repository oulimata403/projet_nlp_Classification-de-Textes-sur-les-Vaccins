FROM python:3.10-slim

WORKDIR /app

# Installer dépendances système nécessaires
RUN apt-get update && apt-get install -y gcc g++ libffi-dev libssl-dev && rm -rf /var/lib/apt/lists/*

# Installer requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code
COPY . .

# Variable PORT imposée par Cloud Run
ENV PORT=8080

# Exposer le port
EXPOSE 8080

# CMD ["uvicorn", "application.main:app", "--host", "0.0.0.0", "--port", "8080"]


# Lancer Streamlit en production
CMD ["streamlit", "run", "app.py", "--server.port=8080", "--server.address=0.0.0.0", "--browser.serverAddress=0.0.0.0", "--server.headless=true"]





