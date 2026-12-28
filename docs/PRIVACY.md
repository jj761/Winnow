# Privacy

Winnow is a student project. This page says what the live app collects, why, and how to remove it. The consent screen shows the same points in short form.

## What is collected
- **A random id**, made when you accept the consent screen and kept in an httpOnly cookie. It is not linked to a name, email, phone number or account.
- **Your chosen topics.**
- **What you were shown and what you did:** which articles each feed page showed and in what order, which ones you viewed (at least half on screen for a second), clicked or marked "not interested", and roughly how long you were away after a click.
- **Timestamps** for all of the above.
- **That you confirmed you are 18 or over**, and which version of the consent text you accepted.

## What is not collected
- No names, emails, phone numbers or accounts.
- No IP addresses. Rate limits use a salted hash that is discarded within minutes, and request logs record only the method, path and status code.
- No precise location, and no tracking across other sites. Winnow sets one cookie and loads no third-party scripts.

## Why
To recommend news to you, and to measure how well the recommender works. Only aggregate numbers (counts, click rates) are ever published. Raw logs are never published or shared.

## How long
Until the project ends, plus 30 days. Then all live user data is deleted.

## How to delete it
Settings → **Delete my data** removes, at once:
- your user record, feed history, events and any device code (Postgres);
- your feature state, seen and hidden lists, per-topic counters, explanations and queued events (Redis);
- the cookie.

Per-article and per-topic totals (for example, "this article was viewed 40 times") hold no user id and stay. So that the system can still check its own numbers, your views and clicks are kept for two days as counts per article and time, with no user id.

**Reset me** clears your history and topics but keeps your session, so you can start fresh without a new cookie.

## Moving to another device
Settings → **Device code** makes a one-time code that works for 10 minutes. Entering it on another device signs that device in as you.
