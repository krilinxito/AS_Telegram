"""
fetch.py [U+2014] Descarga los mensajes del grupo de los ultimos 5 meses.
Guarda en data/raw/raw_messages.json ordenados cronologicamente.
"""

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.tl.types import MessageService

load_dotenv()

API_ID   = int(os.getenv("api_id"))
API_HASH = os.getenv("api_hash")
PHONE    = os.getenv("phone")
SESSION  = os.getenv("session", "anon")
CHAT_ID  = int(os.getenv("chat_id"))

OUTPUT_PATH = Path("data/raw/raw_messages.json")
MONTHS_BACK = 5
CUTOFF_DATE = datetime.now(timezone.utc) - timedelta(days=MONTHS_BACK * 30)


def get_message_type(msg):
    """Clasifica el tipo de mensaje segun su contenido."""
    if isinstance(msg, MessageService):
        return "service"
    if msg.media is None:
        return "message"
    if msg.sticker:
        return "sticker"
    if msg.photo:
        return "photo"
    if msg.gif:
        return "gif"
    if msg.video:
        return "video"
    if msg.voice:
        return "voice"
    if msg.audio:
        return "audio"
    if msg.document:
        return "document"
    return "other"


def get_sender_info(msg):
    """Extrae id y nombre del sender desde la cache de entidades de Telethon."""
    sender = msg.sender  # usa cache interna, sin llamada extra a la API

    if sender is None:
        return msg.sender_id, None

    if hasattr(sender, "first_name"):
        # Usuario individual
        parts = [sender.first_name or "", sender.last_name or ""]
        name = " ".join(p for p in parts if p).strip() or None
        return sender.id, name

    if hasattr(sender, "title"):
        # Canal o grupo anonimo
        return sender.id, sender.title

    return msg.sender_id, None


def get_reactions(msg):
    """Extrae reacciones como dict {emoji: count}. Ignora emojis de pago."""
    if not msg.reactions:
        return {}
    result = {}
    for r in msg.reactions.results:
        if hasattr(r.reaction, "emoticon"):
            result[r.reaction.emoticon] = r.count
    return result


def serialize_message(msg):
    """Convierte un mensaje de Telethon a dict serializable en JSON."""
    sender_id, sender_name = get_sender_info(msg)

    reply_to_id = None
    if msg.reply_to and hasattr(msg.reply_to, "reply_to_msg_id"):
        reply_to_id = msg.reply_to.reply_to_msg_id

    return {
        "id":          msg.id,
        "date":        msg.date.isoformat(),
        "sender_id":   sender_id,
        "sender_name": sender_name,
        "text":        msg.text or "",
        "type":        get_message_type(msg),
        "is_forward":  msg.forward is not None,
        "reply_to_id": reply_to_id,
        "reactions":   get_reactions(msg),
    }


async def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    async with TelegramClient(SESSION, API_ID, API_HASH) as client:
        await client.start(phone=PHONE)

        print(f"Descargando mensajes desde {CUTOFF_DATE.strftime('%Y-%m-%d')} hasta hoy...")
        print("Telethon maneja los rate limits automaticamente, puede tardar unos minutos.\n")

        messages = []
        count = 0

        # iter_messages va del mas reciente al mas viejo por defecto
        async for msg in client.iter_messages(CHAT_ID):
            if msg.date < CUTOFF_DATE:
                break  # llegamos al limite de 5 meses

            messages.append(serialize_message(msg))
            count += 1

            if count % 200 == 0:
                fecha = msg.date.strftime("%Y-%m-%d")
                print(f"  {count} mensajes... (procesando {fecha})")

        # Invertir para orden cronologico (mas viejo primero)
        messages.reverse()

        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(messages, f, ensure_ascii=False, indent=2)

        print(f"\nListo. {count} mensajes guardados en {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
