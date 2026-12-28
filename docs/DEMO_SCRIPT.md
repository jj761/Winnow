# Demo script (2 minutes)

## Before you start

1. `docker compose up -d --build` and wait until `docker compose ps` shows every service healthy, then give it another minute or two: right after a start, ingest is busy embedding new articles and the first feeds can miss the model server's deadline. Stop any other heavy containers.
2. Leave ingest running for at least ten minutes, so the admin page shows a few hundred live articles.
3. Open http://localhost:8080 on a phone on the same network (or in a desktop browser's device toolbar at about 400 px wide). Have the admin page (`/admin`, with `ADMIN_TOKEN`) open in a second tab.
4. If the phone already has a session, open Settings and press **Reset me**, so the demo starts as a brand-new reader.

## The script

**0:00 The pitch (15 s).** "This is Winnow, a news recommender built the way large feeds are: a fast model picks about 500 stories from today's news, a careful model scores them, and a final pass keeps the page varied. The models were trained on 2.6 million real MSN News impressions from Microsoft's MIND dataset, and what you see is today's real news."

**0:15 Consent and topics (15 s).** Accept the consent screen ("nothing is stored before this, and there are no accounts"). Pick three topics that are not sports, say Money and business, Travel and Cars. The first feed is already shaped by them: a new reader gets a short starting history from popular stories in those topics.

**0:30 The feed reshapes (30 s).** Scroll a little, then open three sports stories. Each opens the publisher's site; come back each time. Press **Refresh**. "The clicks reached the model server within a second: the stories I read are gone, and sports now leads the page, while the page stays mixed: at most three stories of one topic in each ten." Point at the sports story at the top. (Sports is used because there is always plenty of it; any topic with a few dozen live stories works.)

**1:00 Why this? (25 s).** Tap **Why this?** on that story. Walk down the panel: the funnel (live articles, candidates, ranked, re-ranked, shown) with the time of each step; where this story came from (nearest-neighbour search, fresh or trending); its rank before and after the ranker; the calibrated click chance; and "because you read", which now names the sports stories just read, marked "read". "Onboarding picks are labelled as picks, because I never read them."

**1:25 Popular vs For you (10 s).** Flip the switch to **Popular**: the same pool as the most clicked stories, seven in ten from my topics (taking turns) and three from everything, with no personal model and no explanations. Flip back.

**1:35 Results (15 s).** Open **Results**. "Offline, on a test day the models never saw, Winnow beats the strongest baseline, live popularity, by 18% nDCG@10 (0.476 against 0.404), far outside the error bars. The whole-pipeline chart shows retrieval keeping 21% of clicks in its 500 and the ranker lifting what reaches the top 10 by 4.6 times."

**1:50 Under the hood (10 s).** Switch to the admin tab: live articles, recsvc and API latency, fallback rate, featurizer lag, and the last skew check. (The time of each pipeline step is in the "Why this?" panel.) "The skew check rebuilds the served features from the logs and compares them value by value, so training and serving provably compute the same thing."

**2:00** Settings, **Delete my data**: "and everything about me is gone."

## If something goes wrong

- **The feed says it fell back to popular stories.** The model server missed its 250 ms deadline because the laptop's CPU was busy: ingest embedding new articles, or other containers running in the same Docker VM. Press Refresh. Each model server worker warms itself up before taking requests, so a restart alone should not cause this. Stop unrelated containers before a demo.
- **Few stories in the feed.** Ingest has not filled the pool yet; the admin page shows the count.
- **Sports does not move up.** Make sure the clicks went through (each opened the publisher's site), then press Refresh rather than scrolling to an old page.
