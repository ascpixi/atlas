# 🦋 Atlas - a personalized Bluesky feed
**Atlas** is an experimental, machine-learning-aided Bluesky feed generator, which learns from the preferences of its users via publicly available data.

## Overview
Atlas uses two different strategies to recommend in-network posts (via the *in-network recommendation algorithm*, or **INRA**) and out-of-network posts (via the *out-of-network recommendation algorithm*, or **ONRA**).

Atlas uses a hybrid model - that is, a traditional algorithm (referred to as the *fixed recommendation algorithm*, or **FRA**), complemented by a machine-learning-based agent (referred to as the *dynamic recommendation algorithm*, or **DRA**), combined by a *fusion layer*. Depending on the confidence of the DRA, the balance between posts recommended by the FRA and DRA shifts. This means that for a cold start, only the FRA will be used to recommend content, up until enough data about the user is available.

## Terms and definitions
For the purposes of this document, the following definitions apply.

**client**: The user for which Atlas should generate a feed.

**account**: An entity which can follow, be followed, like, and publish posts.

**consumer**: An account which views posts recommended to them through the feed. Such an account usually interacts with said posts via liking or reposting.

**producer**: An account which creates posts for others to see and engage with.

**interaction**: Either a like, repost, or reply to a post.

**interacted post**: A post that a user either liked, reposted, or replied to.

### The fixed recommendation algorithm (FRA)
The FRA recommends popular posts, trending on Bluesky as a whole, posts from the client's social graph, and posts made by the accounts which have the highest *interaction ratios* (IRs) with the client.

Posts defined as being in the client's social graph are determined as follows:
- posts created by accounts followed by the client,
- posts that have high IRs with the client's 1-st generation of followed accounts.

The following relations between the user and given account affect the IRs:
- following another account which follows the account in question (smallest boost),
- liking a post of the account (slight boost, increasing exponentially),
- replying to a post of the account (medium boost, increasing exponentially),
- following the account (largest boost).

For a user without any interactions (e.g. a user which has just recently created their account), the FRA will only recommend popular posts.

Popular posts are determined by the amount of likes they receive. The algorithm aims to diversify the content recommended to avoid duplicates (as not to show the user posts they have already seen).

### The machine-learning recommendation algorithm (DRA)
The DRA is a more personalized algorithm, which aims to serve posts that are catered to a clients interests. Each user gets their own DRA model.

The steps taken by the DRA are as follows:
- **sourcing.** An initial number of $N_s$ posts are gathered for further processing.
- **ranking.** All of the posts in the sourced set are ranked, and the top $N$ posts are preserved.
- **sorting.** The final post set is sorted, as to increase variety (to prevent e.g. multiple posts from the same author appearing in the timeline of the user in a row).

#### DRA sourcing
DRA mainly uses **item-based collaborative filtering** for its sourcing step. For the last $N_i$ interacted posts of the user that meet a certain global interaction threshold, the DRA attempts to find other posts that have the most amount of interactions from the accounts that have also interacted with the given posts.

When sourcing posts, the DRA does **not** look at their content - this is unreliable, as some posts do not contain any content at all (e.g. image-only posts) or have their text content formatted in such a way that cannot be picked up by traditional embedding solutions (e.g. inside jokes, new slang, etc.).

### Data sourcing
In order to fill its database, Atlas subscribes to one of Bluesky's public [Jetstream](https://github.com/bluesky-social/jetstream) instances in order to capture and save specific events:
- interactions between posts and users (likes, reposts, or replies),
- deletions of interactions between posts and users,
- 

### Microservices
Atlas is split into multiple microservices, which can run on seperate nodes (or servers):
- *sync* (synchronization), which synchronizes the state of the database with the Bluesky firehose. Also handles backfilling - that is, synchronizing the database with historical records.
- *ml* (machine learning), which handles both model training and inference, for:
    - HIN embeddings via GraphSAGE (also updating its model),
    - client ranker models.
- *feed* (feed generator), which is the publicly facing feed generator server.

All microservices share a single PostgreSQL database.

### Deploying
In order to deploy one or more microservices on a single server, you can use GitHub Releases.
