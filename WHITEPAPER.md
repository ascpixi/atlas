# Atlas, a personalized Bluesky feed
**Atlas** is a machine-learning-aided Bluesky feed generator, which learns from the preferences of its users via publicly available data on the ATmosphere via the AT Protocol.

## Overview
Atlas features three distinct steps when generating a feed for a viewer:
- the **retrieval** phase. We source all possible posts that may be recommended to a user.
- the **filtering** phase. From the large set of posts returned by the retrieval phase, we select a smaller subset that is likely to align with the viewer's preferences.
- the **ranking** phase. We rank each post based on how likely the viewer is to engage with it.

```mermaid
flowchart LR
    R[Retrieval] --> ONRA[ONRA filtering]
    R --> INRA[INRA filtering]
    ONRA --> K[Ranking]
    INRA --> K
```

The user is then served the top $N$ posts, sorted in a way to respect the rankings while also diversifying the feed, depending on the parameters of the feed.

## Retrieval
The inputs to the filtering phase are all of the posts, made in the past 24 hours, with at least 2 likes. The algorithm aims to diversify the content recommended to avoid duplicates (as not to show the user posts they have already seen). Posts that the viewer has already liked, as well as posts from muted producers, are also excluded from the pool.

As replies are difficult to understand without the post they reply to, they are only included if the viewer has a preference for both the producer and the account being replied to.

Each post in the pool is considered by exactly one of the strategies, depending on whether it is in-network or out-of-network:
- The **INRA** filters the pool down to in-network posts, and orders them by how strongly the viewer prefers their producers. If a producer has multiple posts, the ones with the most likes come first.
- The **ONRA** is a more personalized algorithm, which aims to serve posts that are catered to a viewer's interests. It filters the pool to the out-of-network posts whose vectors are the nearest to the preference vector of the viewer, as measured by their [cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity).

For a user without any interactions (e.g. a user which has just recently created their account), Atlas will only recommend popular posts. Popular posts are determined by the amount of likes they receive.

## Filtering
Atlas uses two different filtering strategies to recommend in-network posts (via the *in-network recommendation algorithm*, or **INRA**) and out-of-network posts (via the *out-of-network recommendation algorithm*, or **ONRA**).

The **INRA** recommends posts made by producers that we have already proven the viewer has a preference for. This is mostly derived from their _likes_. For example: if a viewer X has liked 20 posts from producer Y, the INRA is likely to recommend posts from producer Y. The producers are already _in-network_.

The **ONRA** is a machine-learning, model-based collaborative filtering algorithm. The trained model is responsible for placing producers on a shared vector space. Given the collection of posts the viewer has liked before, we derive their preference vector from the producers of said posts. Each post is placed on the same vector space, based on the preferences of the users that have liked it, and we retrieve the posts nearest to the viewer's vector.

### ONRA training
The goal of training is to give each producer $a$ an embedding $e_a$. The model is trained to predict the producer of a post that a user has liked, given the other likes of that same user.

For each like that the model has to predict, 32 other likes of the same user are randomly sampled. The preference vector $u$ of the user is derived from the producers $C$ of the sampled posts:

$$u = \frac{\sum_{a \in C} e_a}{\left\lVert \sum_{a \in C} e_a \right\rVert}$$

Likes are processed in batches of 4096. For each user in the batch, the producer of the liked post serves as the positive example, while the producers for all other users in the batch serve as negative examples. The model is optimized via a softmax cross-entropy loss over the following scores:

$$s(u, a) = \frac{u \cdot e_a}{\tau \lVert e_a \rVert} - \log q_a, \quad \tau = 0.07$$

where $q_a$ is the share of all likes received by the producer. Popular producers are sampled as negative examples much more often than others, which would otherwise cause the model to avoid them. Subtracting $\log q_a$ compensates for this, and is referred to as the [logQ correction](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/).

Producers liked by fewer than 5 accounts do not receive an embedding, as there is not enough data to reliably describe them.

### Real-time updates
The embeddings of producers only change when a new model is trained. Preference vectors and post vectors, on the other hand, are updated live, every time an account likes a post:

1. The preference vector $I_u$ of the account moves towards the embedding of the producer. Older likes gradually decay, with their weight being halved after 50 newer likes:

   $$I_u \leftarrow 0.5^{1/50} \cdot I_u + e_a$$

2. The vector $P$ of the post moves towards the preference vector of the account:

   $$P \leftarrow P + \frac{I_u}{\lVert I_u \rVert}$$

As such, a post is described by the accounts that have liked it. The ONRA does **not** look at its content - this is unreliable, as some posts do not contain any content at all (e.g. image-only posts) or have their text content formatted in such a way that cannot be picked up by traditional embedding solutions (e.g. memes, inside jokes, etc.).

## Ranking
Let $N_o$ be the number of posts in the set returned by the filtering phase.

The rank $r$ of a post is a weighted sum of four signals, each normalized to have a mean of 0 and a standard deviation of 1 across all of the selected posts:

$$r = s_f + s_c + 0.5 \cdot s_p - 0.3 \cdot s_a$$

- **filtering order** ($s_f$). Posts that were placed higher by the INRA or the ONRA receive a higher score.
- **content similarity** ($s_c$). The text and images of the post are compared with those of the last $N_o$ posts the viewer has liked. The score is the average similarity to the 10 closest ones.
- **popularity** ($s_p$). Posts with more likes receive a higher score, on a logarithmic scale.
- **contention** ($s_a$). Posts with a large amount of replies and quotes in comparison to their likes are likely to be arguments, and as such, receive a lower score.

Contention is calculated as follows, where quotes have twice the weight of replies:

$$\log \frac{\text{replies} + 2 \cdot \text{quotes} + 1}{\text{likes} + 5}$$

### Content similarity
Text is embedded via [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), and images via [CLIP](https://huggingface.co/openai/clip-vit-base-patch32). If both posts contain text and an image, the average of both similarities is used. Posts with fewer than 25 letters are treated as if they had no text, as very short texts (e.g. "good morning!") appear similar to almost everything.

As content is an unreliable signal on its own, it is only used to rank posts that have already been selected based on the preferences of other users.

### Sorting
Posts are served in the order of their rank. In order to diversify the feed, a single producer may have at most 2 posts in it, with at least 6 other posts between them.

## Feedback
Viewers can provide explicit feedback on posts in the feed, which affects future recommendations:
- **"Show more like this"** is equivalent to 2 likes, for both the producer and the preference vector of the viewer.
- **"Show less like this"** mutes the producer for 3 days, and lowers the rank of the 1% of posts with the most similar content. Only the last 32 of such requests are taken into account.
