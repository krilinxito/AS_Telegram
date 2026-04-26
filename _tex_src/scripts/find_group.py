"""
find_group.py [U+2014] Lista todos los dialogos de la cuenta para identificar el chat_id del grupo.
Ejecutar una sola vez. No descarga mensajes.
"""

import asyncio
import os
from dotenv import load_dotenv
from telethon import TelegramClient

load_dotenv()

API_ID   = int(os.getenv("api_id"))
API_HASH = os.getenv("api_hash")
PHONE    = os.getenv("phone")
SESSION  = os.getenv("session", "anon")


async def main():
    async with TelegramClient(SESSION, API_ID, API_HASH) as client:
        await client.start(phone=PHONE)
        print(f"\n{'ID':>15}  {'Tipo':<10}  Nombre")
        print("-" * 60)

        async for dialog in client.iter_dialogs():
            tipo = type(dialog.entity).__name__  # User, Chat, Channel, etc.
            print(f"{dialog.id:>15}  {tipo:<10}  {dialog.name}")

    print("\nCopia el ID del grupo en el campo chat_id de tu .env")


if __name__ == "__main__":
    asyncio.run(main())
