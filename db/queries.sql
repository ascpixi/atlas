-- All Atlas-defined prepared statements should be prefixed with "atlq_".

-- Selects top N popular posts, posted before the given timestamp. This generally should be
-- cached by consumers. The popularity of a post is determined by its number of interactions.
-- 
-- Parameters:
--      $1: the numbers of posts to retrieve.
--      $2: the time that the candidate posts must be created after.
PREPARE atlq_get_popular (int, timestamp) AS
    SELECT * FROM atl_posts
    WHERE posted_at > $2
    ORDER BY num_interactions DESC
    LIMIT $1

-- Gets the posts the user last interacted with that meet the given interaction threshold
-- (i.e., their interactino count must be larger than the interaction threshold).
--
-- Parameters:
--      $1: the target user IID (incremental ID)
--      $2: the interaction threshold
--      $3: amount of last-interacted posts of the user to take into account
--          (excluding posts that do not meet the interaction threshold)
PREPARE atlq_get_oon_basis (int, int, int) AS
    SELECT DISTINCT ON (atl_interactions.post_iid) atl_posts.*
    FROM atl_interactions
    INNER JOIN atl_posts ON atl_interactions.post_iid = atl_posts.iid
    WHERE atl_interactions.user_iid = $1
    AND (
        SELECT COUNT(*) FROM atl_interactions AS sub_interactions
        WHERE sub_interactions.post_iid = atl_interactions.post_iid
    ) > $2
    ORDER BY atl_interactions.created_at DESC
    LIMIT $3;

-- Gets posts similar to the given post via item-based collaborative filtering.
-- This query implements a similarity search based on user interaction patterns.
-- 
-- Posts are ranked by:
-- 1. Number of shared interactions (primary)
-- 2. Number of users in common (secondary)
-- 3. Overall post popularity (tertiary)
--
-- Parameters:
--      $1: the target post ID to find similar posts for
--      $2: maximum number of similar posts to return
--
-- Returns all columns from atl_posts table, plus:
--     * shared_interaction_count: number of interactions in common
--     * common_users: number of users who interacted with both posts
--     * interaction_pairs: string showing types of interactions that occurred together
--     * user_overlap_ratio: proportion of target post's users who also interacted with this post
PREPARE atlq_get_similar_posts (int, int) AS
    WITH target_interactions AS (
        -- Get all interactions for the target post
        SELECT user_iid, interaction_type
        FROM atl_interactions
        WHERE post_iid = $1
    ),
    shared_interactions AS (
        SELECT 
            i.post_iid,
            COUNT(*) as shared_interaction_count,
            COUNT(DISTINCT i.user_iid) as common_users,
            STRING_AGG(DISTINCT i.interaction_type || '/' || ti.interaction_type, ', ') as interaction_pairs
        FROM atl_interactions i
        INNER JOIN target_interactions ti ON i.user_iid = ti.user_iid
        WHERE i.post_iid != $1 -- Exclude the target post
        GROUP BY i.post_iid
    )
    SELECT 
        p.*,
        si.shared_interaction_count,
        si.common_users,
        si.interaction_pairs,
        (si.common_users::float / (
            SELECT COUNT(DISTINCT user_iid) FROM atl_interactions WHERE post_iid = $1
        )) AS user_overlap_ratio
    FROM shared_interactions si
    INNER JOIN atl_posts p ON si.post_iid = p.iid
    WHERE si.common_users >= 2  -- Require at least 2 users in common
    ORDER BY 
        si.shared_interaction_count DESC,  -- Primary sort by number of shared interactions
        si.common_users DESC,              -- Secondary sort by number of common users
        p.num_interactions DESC            -- Tertiary sort by overall post popularity
    LIMIT $2;