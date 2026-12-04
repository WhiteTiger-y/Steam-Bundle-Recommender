"""The one rule for "is this Steam item a game?", shared by the pipeline and the notebooks.

Every item gets a role, checked in this order:

1. ``dlc``       the store marks it as Downloadable Content
2. ``software``  one of its store genres is a software genre
3. a name rule:  whole words in the name, case-insensitive
   - ``test_or_beta``  test builds, betas, demos, benchmarks, unstable branches
   - ``tool``          SDKs, servers, editors, tutorials, hardware apps
   - ``dlc``           soundtracks and other extras
   - ``media``         videos: web series, player profiles, commentaries
4. ``game``      everything else, including owned items with no store metadata

Rules make mistakes both ways (DLC Quest is a game; a web series has no
telltale word). Known mistakes are corrected by app ID in
``cleaning/reference/item_role_overrides.csv``, which step 2 applies last.
Do not fix them with broad words such as "modeling": those would remove real
games.

Patterns use syntax that Python ``re`` and Spark (Java) regular expressions
read the same way. "Test Drive" is a racing series, so "test" followed by
"drive" is allowed.
"""
import re

from pyspark.sql import functions as F

ROLES = ('game', 'test_or_beta', 'tool', 'software', 'dlc', 'media')

SOFTWARE_GENRES = ('Animation & Modeling', 'Audio Production', 'Design & Illustration', 'Education',
                   'Photo Editing', 'Software Training', 'Utilities', 'Video Production', 'Web Publishing')

NAME_RULES = (
    ('test_or_beta', r'test(?!\s+drive)|testing|playtest|beta|demo|benchmark|unstable'),
    ('tool', r'sdk|server|dedicated|editor|tutorial|resource archiver|steam controller|steam link'),
    ('dlc', r'soundtrack|ost|dlc|bonus content|artbook|wallpapers?'),
    ('media', r'web series|player profiles?|streaming|trailer|commentary|the making of'),
)

DLC_SPEC = 'Downloadable Content'


def _pattern(words):
    return r'(?i)\b(?:' + words + r')\b'


def name_role(name):
    """Role implied by the name alone, or None (pure Python, for notebooks and tests)."""
    for role, words in NAME_RULES:
        if name and re.search(_pattern(words), name):
            return role
    return None


def role_columns(name='name', genres='genres', specs='specs'):
    """Spark columns (role, role_reason) for a frame with name, genres and specs columns."""
    software = F.array(*[F.lit(g) for g in SOFTWARE_GENRES])
    name_col = F.coalesce(F.col(name), F.lit(''))
    reason = F.when(F.array_contains(F.coalesce(F.col(specs), F.array().cast('array<string>')), DLC_SPEC),
                    F.lit('dlc_spec'))
    reason = reason.when(F.size(F.array_intersect(F.coalesce(F.col(genres), F.array().cast('array<string>')),
                                                  software)) > 0, F.lit('software_genre'))
    for role, words in NAME_RULES:
        reason = reason.when(name_col.rlike(_pattern(words)), F.lit(f'name:{role}'))
    reason = reason.otherwise(F.lit('none'))
    role = (F.when(reason == 'dlc_spec', 'dlc').when(reason == 'software_genre', 'software')
            .when(reason.startswith('name:'), F.substring_index(reason, ':', -1)).otherwise('game'))
    return role, reason
