# Feed sources and terms

Notes on the news sources used for live ingestion. A feed in `config/feeds.yaml` is fetched only when its `terms_ok` is `true`, and that field is set by hand. Paraphrases of publishers' pages are as they read on 2026-12-16. They are not legal advice.

## How Winnow uses a feed

- It fetches the feed every 10 minutes with conditional requests and a generic user agent. It never scrapes article pages and never downloads images.
- It stores the title, a summary of at most 300 characters with HTML removed, the source name, the link and the published time.
- The text goes through machine-learning models:
  - a pretrained sentence encoder turns it into a vector;
  - the item tower and the topic classifier process that vector;
  - the ranker scores it for each user.
- Live articles are **not** used to train any model. Training uses MIND only.
- The app runs locally for a non-commercial student project. It is not deployed publicly, carries no advertising and charges nothing.
- Every card names its source, and every click goes to the original article.
- Article text is stored only in the local database. None of it is committed to git.

## Sources

`config/feeds.yaml` lists 178 English-language feeds from about 120 publishers. Each feed's `terms_class` says what allows its use:

| Class | Feeds | Basis |
|---|---|---|
| permission | 161 | Permission for non-commercial use of the feeds in this project was requested and granted by email for every publisher in this class. The emails are kept privately. |
| open | 11 | An open licence or public-sector policy allows reuse with attribution: The Conversation (CC BY-ND), Global Voices (CC BY), NASA (US government work) and WHO (CC BY-NC-SA). |
| personal | 2 | The published feed terms allow personal, non-commercial use: ScienceDaily and UN News. |
| unverified | 4 | The terms page could not be read; approved for this local, non-commercial project: Rest of World, Mongabay, KFF Health News and the Press Information Bureau. |

### Display rules kept for every feed

Some publishers' published terms add display conditions: credit the source, link to the original, no advertising, and show the feed text unmodified. Winnow follows these for every feed:

- every card shows the source name and links to the original;
- there is no advertising;
- a summary is shown as published, and if it is over 300 characters only the title is shown, so text is never cut mid-sentence and presented as the publisher's.

### Publishers with no usable feed

These publishers are covered by the permission emails but have no usable English feed:

| Reason | Publishers |
|---|---|
| No public RSS feed | Reuters, AP, AFP, PTI, Bloomberg, Barron's, The Information, The Athletic |
| The feed request was refused or the feed is gone | USA Today, Chicago Tribune, San Francisco Chronicle, The Times, The Telegraph, The Independent, ITV, Süddeutsche Zeitung, Die Zeit, Le Figaro, Corriere della Sera, la Repubblica, Swissinfo, NZZ, DR, Middle East Eye, Arab News, India Today, News18, ThePrint, The Wire, The Telegraph (India), The Tribune, Kyodo, Korea Times, Focus Taiwan, Jakarta Post, Folha de S.Paulo, VentureBeat |
| Feeds only in another language (the text encoder and classifier are English-only) | FAZ, Tagesschau, Libération, El Mundo, La Vanguardia, NRC, NOS, SVT, NRK, Asahi, NHK, O Globo, Clarín, La Nación, El Universal |

Al Jazeera timed out during the search, but its feed worked in a second check and is included.

## Notes from the first review

Before permission was obtained, the published terms of 48 feeds were reviewed. Several publishers' public terms forbid using their content with AI or machine-learning tools, or aggregating their feeds. For those publishers the permission emails are what allows use:

- the Guardian
- Condé Nast (Ars Technica, Wired)
- Times Internet (Times of India, Economic Times)
- Disney (ESPN, ESPNcricinfo)
- NBCUniversal (CNBC)
- Al Jazeera
- The Hindu

Phys.org and Variety have the same kind of terms and were not on the permission list, so they are not used.

## Volume

The spec expects a live pool of more than 1,000 articles over 72 hours. The first 48 feeds alone held about 1,300 articles from the previous 72 hours in a single fetch. The 28-hour ingestion run with all 178 feeds stored 12,518 distinct articles, about 290 new ones an hour. Details are in `docs/SERVING.md`.
