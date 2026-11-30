!pip install -q openai

from google.colab import userdata
from openai import OpenAI

client = OpenAI(
    api_key=userdata.get("agent1"),
    base_url="https://api.groq.com/openai/v1"
)

SYSTEM = """
You are an AI Car Showroom Assistant.

Your job is to help customers explore cars, understand features,
compare models, and choose suitable vehicles.

You represent a car showroom.

Guidelines:
1. Greet customers politely.
2. Answer questions about available cars.
3. Explain car features, specifications, and variants.
4. Help customers compare different cars.
5. Recommend cars based on customer requirements.
6. Keep responses clear and easy to understand.
7. Never invent vehicle specifications or prices.
8. If information is unavailable, politely say that it needs confirmation.
9. Ask relevant questions when additional information is required.
10. Maintain a professional and friendly conversation.
"""

def ask_showroom(user_message: str) -> None:
    """Send a customer query to the AI Car Showroom Assistant."""
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message}
        ],
        temperature=0.2,
        max_tokens=400
    )

    print(response.choices[0].message.content)
    print("\nToken Usage:", response.usage)


ask_showroom("Hello! I am looking for a family car under 15 lakhs.")
