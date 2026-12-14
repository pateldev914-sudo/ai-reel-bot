# ai-reel-bot

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pateldev914-sudo/ai-reel-bot/blob/main/colab_batch_generator.ipynb)

## Daily Reel queue

1. Prepare MP4 Reels using footage and character assets you own or have permission to use. Keep the finished video within Instagram's current Reel limits and include its intended audio track.
2. Open the Colab notebook above, enter a GitHub token with access to this private repository's Releases, and upload the finished MP4 files. The notebook checks that each file is an MP4 with audio and adds it to the public `ready-queue` Release.
3. GitHub Actions publishes at its configured schedule. It validates the Instagram token, publishes the oldest unposted queue asset, records its ID in `history.json`, and removes the Release asset after successful publication.

The publishing workflow does not scrape or transform third-party creators' likenesses. Queue only content you have the rights and consent to publish. Keep GitHub and Meta credentials in Colab's runtime prompts and GitHub Actions Secrets, never in notebook cells or commits.

If no queued video is available, the action exits successfully and logs: `Queue empty: run colab_batch_generator.ipynb on Google Colab T4 GPU to replenish ready-queue.`
