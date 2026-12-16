# Eval Report

- **Questions:** 20
- **Passed:** 19 / 20
- **Keyword-match accuracy:** 95.0%
- **Judge accuracy:** not run (use --judge to grade with the LLM judge)
- **Format compliance:** 100.0% (20 / 20 answers in the required JSON shape)
- **Mean keyword score:** 0.93
- **Avg latency:** 0.00s per question
- **Total tokens:** 199 in / 1341 out
- **Total estimated cost:** 0.8345 USD
- **Pass threshold:** score >= 0.5

## Per-category accuracy

| Category | Questions | Passed | Keyword-match | Mean score | Judge | Format |
|----------|----------:|-------:|--------------:|-----------:|------:|-------:|
| brewing | 4 | 4 | 100.0% | 1.00 | — | 100.0% |
| company | 4 | 4 | 100.0% | 1.00 | — | 100.0% |
| policies | 4 | 4 | 100.0% | 1.00 | — | 100.0% |
| pricing | 4 | 3 | 75.0% | 0.75 | — | 100.0% |
| products | 4 | 4 | 100.0% | 0.88 | — | 100.0% |

## Per-question results

| # | Category | Score | Judge | Format | Latency (s) | Question |
|---:|----------|------:|------:|:------:|------------:|----------|
| 1 | company | 1.00 | — | ok | 0.02 | When was Blue Peak Coffee Roasters founded? |
| 2 | company | 1.00 | — | ok | 0.00 | Who founded Blue Peak Coffee Roasters? |
| 3 | company | 1.00 | — | ok | 0.00 | Where is the flagship Blue Peak store located? |
| 4 | company | 1.00 | — | ok | 0.00 | How many store locations does Blue Peak have? |
| 5 | products | 1.00 | — | ok | 0.00 | What is the Summit Blend? |
| 6 | products | 0.50 | — | ok | 0.00 | Which Blue Peak coffee is a dark roast? |
| 7 | products | 1.00 | — | ok | 0.00 | Does Blue Peak sell decaf coffee? |
| 8 | products | 1.00 | — | ok | 0.00 | What cold brew product does Blue Peak sell? |
| 9 | pricing | 1.00 | — | ok | 0.00 | How much does a 12oz bag of Summit Blend cost? |
| 10 | pricing | 1.00 | — | ok | 0.00 | How much is the Midnight Dark roast? |
| 11 | pricing | 1.00 | — | ok | 0.00 | What is the monthly subscription price? |
| 12 | pricing | 0.00 | — | ok | 0.00 | How much do you need to spend for free shipping? |
| 13 | policies | 1.00 | — | ok | 0.00 | What is Blue Peak's return policy? |
| 14 | policies | 1.00 | — | ok | 0.00 | Can I pause my coffee subscription? |
| 15 | policies | 1.00 | — | ok | 0.00 | How does the Peak Points loyalty program work? |
| 16 | policies | 1.00 | — | ok | 0.00 | Are Blue Peak's coffee bags compostable? |
| 17 | brewing | 1.00 | — | ok | 0.00 | What coffee-to-water ratio does Blue Peak recommend for pour-over? |
| 18 | brewing | 1.00 | — | ok | 0.00 | What water temperature should I use for pour-over? |
| 19 | brewing | 1.00 | — | ok | 0.00 | What grind size is best for pour-over? |
| 20 | brewing | 1.00 | — | ok | 0.00 | When are the Saturday coffee cuppings held? |

## Findings

- **Weakest category (keyword match): pricing** — 3/4 passed (75%, mean score 0.75). Look at the failed questions in this category first: either the knowledge base is missing the fact, the retriever is picking the wrong chunk, or the expected keywords are worded differently from the KB.
- **1 question(s) failed.** The worst ones:
  - "How much do you need to spend for free shipping?" (score 0.00; missing keywords: $35, free shipping)
- **Slowest question:** "When was Blue Peak Coffee Roasters founded?" at 0.02s.
