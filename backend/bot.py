"""SafeTrail KG Telegram bot.

No extra packages: it talks to the Telegram Bot API with `requests`
(long polling) in background threads inside the FastAPI server.

Who uses it:
  * the contact (family/friend) opens  t.me/<bot>?start=plan_<id>  -> subscribed to the plan
  * the hiker opens                     t.me/<bot>?start=hike_<id>  -> can share live location
                                                                      and press "I'm back"
What it does:
  * 30 min before the return time: reminds the hiker
  * return time passed, no check-in: alerts the contact with route, last point, what to do
"""
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone

import requests

KG_TZ = timezone(timedelta(hours=6))          # Kyrgyzstan, no daylight saving


def now_kg() -> datetime:
    """Current Bishkek time without tzinfo (plans store local times)."""
    return datetime.now(KG_TZ).replace(tzinfo=None)


TXT = {
    "welcome": {
        "ru": "🏔 <b>Safe Trail KG</b> — безопасные походы в горах Кыргызстана.\n\nВыберите маршрут в приложении, посмотрите риск и оставьте план. Если вы не вернётесь вовремя, я предупрежу ваших близких.",
        "ky": "🏔 <b>Safe Trail KG</b> — Кыргызстандын тоолорунда коопсуз жүрүштөр.\n\nКолдонмодо маршрут тандап, тобокелди көрүп, план калтырыңыз. Убагында кайтпасаңыз, жакындарыңызга кабар берем.",
        "en": "🏔 <b>Safe Trail KG</b> — safer hiking in the mountains of Kyrgyzstan.\n\nPick a route in the app, check the risk and leave a plan. If you don't come back on time, I'll alert your family.",
    },
    "open_app": {"ru": "Открыть Safe Trail", "ky": "Safe Trail ачуу", "en": "Open Safe Trail"},
    "no_plan": {"ru": "План не найден.", "ky": "План табылган жок.", "en": "Plan not found."},
    "contact_ok": {
        "ru": "✅ Вы подписаны на план <b>{name}</b>.\n\n🥾 Маршрут: {route}\n📅 {date}, вернуться до <b>{back}</b>\n\nЕсли {name} не отметит возвращение вовремя, я сразу пришлю вам уведомление.",
        "ky": "✅ Сиз <b>{name}</b> планына жазылдыңыз.\n\n🥾 Маршрут: {route}\n📅 {date}, <b>{back}</b> чейин кайтуу\n\nЭгер {name} убагында кайтканын белгилебесе, сизге дароо кабар жөнөтөм.",
        "en": "✅ You're subscribed to <b>{name}</b>'s trip plan.\n\n🥾 Route: {route}\n📅 {date}, back by <b>{back}</b>\n\nIf {name} doesn't check in on time, I'll alert you right away.",
    },
    "hiker_ok": {
        "ru": "Привет, {name}! 👋\n\n🥾 {route}\n📅 {date}, вернуться до <b>{back}</b>\n\n📍 Чтобы близкие знали, где вы: нажмите 📎 → <b>Геопозиция</b> → <b>Транслировать геопозицию</b> (на 8 часов). Я сохраню последнюю точку, даже если связь пропадёт.\n\nКогда вернётесь, нажмите кнопку ниже 👇",
        "ky": "Салам, {name}! 👋\n\n🥾 {route}\n📅 {date}, <b>{back}</b> чейин кайтуу\n\n📍 Жакындарыңыз кайда экениңизди билиши үчүн: 📎 → <b>Геопозиция</b> → <b>Геопозицияны көрсөтүү</b> (8 саатка). Байланыш үзүлсө да акыркы чекитти сактайм.\n\nКайтып келгенде төмөнкү баскычты басыңыз 👇",
        "en": "Hi {name}! 👋\n\n🥾 {route}\n📅 {date}, back by <b>{back}</b>\n\n📍 So your family knows where you are: tap 📎 → <b>Location</b> → <b>Share live location</b> (for 8 hours). I'll keep your last point even if the signal drops.\n\nWhen you're back, press the button below 👇",
    },
    "back_btn": {"ru": "✅ Я вернулся", "ky": "✅ Мен кайтып келдим", "en": "✅ I'm back"},
    "loc_ok": {"ru": "📍 Точка сохранена.", "ky": "📍 Чекит сакталды.", "en": "📍 Location saved."},
    "remind": {
        "ru": "⏰ Через 30 минут ваше время возвращения (<b>{back}</b>).\nЕсли вы уже внизу, нажмите кнопку, чтобы близкие не волновались.",
        "ky": "⏰ 30 мүнөттөн кийин кайтуу убактыңыз (<b>{back}</b>).\nЭгер ылдый түшүп калсаңыз, жакындарыңыз тынчсызданбашы үчүн баскычты басыңыз.",
        "en": "⏰ Your return time (<b>{back}</b>) is in 30 minutes.\nIf you're already down, press the button so your family doesn't worry.",
    },
    "home_hiker": {"ru": "🎉 Отлично, вы вернулись! Близкие получили сообщение.", "ky": "🎉 Абдан жакшы, кайтып келдиңиз! Жакындарыңызга кабар жөнөтүлдү.",
                   "en": "🎉 Great, you're back! Your family has been told."},
    "home_contact": {"ru": "✅ <b>{name}</b> вернулся(ась) с маршрута «{route}». Всё в порядке.",
                     "ky": "✅ <b>{name}</b> «{route}» маршрутунан кайтып келди. Баары жакшы.",
                     "en": "✅ <b>{name}</b> is back from “{route}”. All good."},
    "alert": {
        "ru": "⚠️ <b>{name} не отметил(а) возвращение</b>\n\n🥾 Маршрут: {route}\n🕒 Должен(на) был(а) вернуться до: <b>{back}</b> (прошло {late} мин)\n📍 Последняя точка: {point}\n\n<b>Что делать:</b>\n1. Позвоните {name}. В горах связь может пропадать.\n2. Если не удаётся связаться, звоните в МЧС: <b>112</b>. Назовите маршрут, время выхода и последнюю точку.",
        "ky": "⚠️ <b>{name} кайтканын белгилеген жок</b>\n\n🥾 Маршрут: {route}\n🕒 Кайтуу убактысы: <b>{back}</b> ({late} мүн. өттү)\n📍 Акыркы чекит: {point}\n\n<b>Эмне кылуу керек:</b>\n1. {name} чалыңыз. Тоодо байланыш үзүлүшү мүмкүн.\n2. Байланыша албасаңыз, ӨКМге чалыңыз: <b>112</b>. Маршрутту, чыккан убакытты жана акыркы чекитти айтыңыз.",
        "en": "⚠️ <b>{name} hasn't checked in</b>\n\n🥾 Route: {route}\n🕒 Was due back by: <b>{back}</b> ({late} min ago)\n📍 Last point: {point}\n\n<b>What to do:</b>\n1. Call {name}. Signal in the mountains can drop.\n2. If you can't reach them, call the emergency service: <b>112</b>. Give the route, start time and last point.",
    },
    "last_point": {"ru": "{t} — <a href=\"{url}\">открыть на карте</a>", "ky": "{t} — <a href=\"{url}\">картадан ачуу</a>",
                   "en": "{t} — <a href=\"{url}\">open on map</a>"},
    "no_point": {"ru": "нет данных, начало маршрута — <a href=\"{url}\">на карте</a>",
                 "ky": "маалымат жок, маршруттун башы — <a href=\"{url}\">картада</a>",
                 "en": "no data; trailhead — <a href=\"{url}\">on map</a>"},
}


def t(key, lang, **kw):
    return TXT[key].get(lang, TXT[key]["ru"]).format(**kw)


def map_url(lat, lon):
    return f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=14/{lat}/{lon}"


class Bot:
    def __init__(self, token: str, db, plan_route, route_name, on_checkin, web_url: str = "", grace_min: int = 30):
        self.api = f"https://api.telegram.org/bot{token}/"
        self.db, self.plan_route, self.route_name, self.on_checkin = db, plan_route, route_name, on_checkin
        self.web_url = web_url
        self.grace = timedelta(minutes=grace_min)       # people are often a bit late: wait before alarming
        self.username = self.call("getMe")["username"]

    # --- Telegram API ---------------------------------------------------------
    def call(self, method, **params):
        r = requests.post(self.api + method, json=params, timeout=40)
        data = r.json()
        if not data.get("ok"):
            raise RuntimeError(f"{method}: {data.get('description')}")
        return data["result"]

    def send(self, chat_id, text, buttons=None):
        params = {"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True}
        if buttons:
            params["reply_markup"] = {"inline_keyboard": buttons}
        try:
            return self.call("sendMessage", **params)
        except Exception as e:                                          # noqa: BLE001
            print("Bot send failed:", e)

    def back_button(self, plan):
        return [[{"text": t("back_btn", plan["lang"]), "callback_data": f"back_{plan['id']}"}]]

    # --- plans ----------------------------------------------------------------
    def plan(self, plan_id):
        with self.db() as con:
            row = con.execute("SELECT * FROM plans WHERE id=?", (plan_id,)).fetchone()
        return dict(row) if row else None

    def set_plan(self, plan_id, **fields):
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.db() as con:
            con.execute(f"UPDATE plans SET {cols} WHERE id=?", (*fields.values(), plan_id))

    def plan_text_args(self, p):
        route = self.plan_route(p)
        back = datetime.fromisoformat(p["return_by"])
        return {"name": p["hiker_name"], "route": self.route_name(route, p["lang"]),
                "date": back.strftime("%d.%m"), "back": back.strftime("%H:%M")}

    # --- incoming updates ---------------------------------------------------------
    def handle(self, u):
        if "callback_query" in u:
            cb = u["callback_query"]
            self.call("answerCallbackQuery", callback_query_id=cb["id"])
            if cb.get("data", "").startswith("back_"):
                self.on_checkin(int(cb["data"][5:]))
            return
        msg = u.get("message") or u.get("edited_message")
        if not msg:
            return
        chat = msg["chat"]["id"]
        lang = {"ky": "ky", "en": "en"}.get((msg.get("from") or {}).get("language_code", "")[:2], "ru")

        if "location" in msg:                                   # live location updates come as edited messages
            loc = msg["location"]
            with self.db() as con:
                row = con.execute("SELECT id, lang FROM plans WHERE hiker_chat_id=? AND checked_in=0 "
                                  "ORDER BY id DESC LIMIT 1", (chat,)).fetchone()
                if row:
                    con.execute("UPDATE plans SET last_lat=?, last_lon=?, last_time=? WHERE id=?",
                                (loc["latitude"], loc["longitude"], now_kg().isoformat(timespec="minutes"), row["id"]))
            if row and "message" in u and not loc.get("live_period"):
                self.send(chat, t("loc_ok", row["lang"]))
            return

        text = msg.get("text", "")
        if not text:
            return
        if not text.startswith("/start"):                       # any other text: show the welcome + app button
            text = "/start"
        arg = text.split(maxsplit=1)[1] if " " in text else ""
        kind, _, num = arg.partition("_")
        if kind in ("plan", "hike") and num.isdigit():
            p = self.plan(int(num))
            if not p:
                self.send(chat, t("no_plan", lang))
                return
            if kind == "plan":
                self.set_plan(p["id"], contact_chat_id=chat)
                self.send(chat, t("contact_ok", p["lang"], **self.plan_text_args(p)))
            else:
                self.set_plan(p["id"], hiker_chat_id=chat)
                self.send(chat, t("hiker_ok", p["lang"], **self.plan_text_args(p)), self.back_button(p))
            return

        buttons = None
        if self.web_url.startswith("https://"):
            buttons = [[{"text": "🏔 " + t("open_app", lang), "web_app": {"url": self.web_url}}]]
        self.send(chat, t("welcome", lang), buttons)

    def poll(self):
        offset = None
        while True:
            try:
                updates = self.call("getUpdates", timeout=25, offset=offset,
                                    allowed_updates=["message", "edited_message", "callback_query"])
                for u in updates:
                    offset = u["update_id"] + 1
                    try:
                        self.handle(u)
                    except Exception:                               # noqa: BLE001
                        traceback.print_exc()
            except Exception as e:                                  # noqa: BLE001
                print("Bot polling error:", e)
                time.sleep(5)

    # --- reminders and alerts ---------------------------------------------------------
    def watch(self):
        while True:
            try:
                self.check_once()
            except Exception:                                       # noqa: BLE001
                traceback.print_exc()
            time.sleep(30)

    def check_once(self):
                now = now_kg()
                soon = (now + timedelta(minutes=30)).isoformat(timespec="seconds")
                with self.db() as con:
                    remind = con.execute("SELECT * FROM plans WHERE checked_in=0 AND reminded=0 AND hiker_chat_id IS NOT NULL "
                                         "AND return_by <= ?", (soon,)).fetchall()
                    overdue = con.execute("SELECT * FROM plans WHERE checked_in=0 AND alerted=0 AND contact_chat_id IS NOT NULL "
                                          "AND return_by <= ?", ((now - self.grace).isoformat(timespec="seconds"),)).fetchall()
                for p in map(dict, remind):
                    self.set_plan(p["id"], reminded=1)
                    self.send(p["hiker_chat_id"], t("remind", p["lang"], **self.plan_text_args(p)), self.back_button(p))
                for p in map(dict, overdue):
                    self.set_plan(p["id"], alerted=1)
                    self.alert(p, now)

    def alert(self, p, now):
        args = self.plan_text_args(p)
        late = int((now - datetime.fromisoformat(p["return_by"])).total_seconds() // 60)
        route = self.plan_route(p)
        if p.get("last_lat") is not None:
            lat, lon = p["last_lat"], p["last_lon"]
            point = t("last_point", p["lang"], t=p["last_time"][11:16], url=map_url(lat, lon))
        else:
            lat, lon = route["start"]
            point = t("no_point", p["lang"], url=map_url(lat, lon))
        self.send(p["contact_chat_id"], t("alert", p["lang"], late=late, point=point, **args))
        try:
            self.call("sendLocation", chat_id=p["contact_chat_id"], latitude=lat, longitude=lon)
        except Exception as e:                                      # noqa: BLE001
            print("Bot location failed:", e)

    def notify_back(self, p):
        """Called after a check-in (from the app or the bot button)."""
        args = self.plan_text_args(p)
        if p.get("hiker_chat_id"):
            self.send(p["hiker_chat_id"], t("home_hiker", p["lang"]))
        if p.get("contact_chat_id"):
            self.send(p["contact_chat_id"], t("home_contact", p["lang"], **args))

    def setup_menu(self):
        """A permanent 'Safe Trail' button next to the message box, so nobody has to type /start."""
        try:
            self.call("setMyCommands", commands=[{"command": "start", "description": "Safe Trail KG"}])
            if self.web_url.startswith("https://"):
                self.call("setChatMenuButton", menu_button={"type": "web_app", "text": "Safe Trail",
                                                            "web_app": {"url": self.web_url}})
        except Exception as e:                                      # noqa: BLE001
            print("Bot menu setup failed:", e)

    def start(self):
        self.setup_menu()
        threading.Thread(target=self.poll, daemon=True).start()
        threading.Thread(target=self.watch, daemon=True).start()
        print(f"Telegram bot @{self.username} is running")
