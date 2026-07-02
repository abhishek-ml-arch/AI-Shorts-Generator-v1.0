"""Content classification and specialized editing prompts.

Detects the video content type and returns a specialized LLM prompt
tailored to how professional editors handle that specific genre.

Supported categories:
  sports, podcast, interview, tutorial, comedy, gaming, travel,
  cooking, news, motivation, other

Each category has its own editing philosophy and timing rules.
"""

import logging
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

LLMFn = Callable[[str], str]

# ---------------------------------------------------------------------------
# Content types
# ---------------------------------------------------------------------------

CONTENT_TYPES = [
    "sports", "podcast", "interview", "tutorial",
    "comedy", "gaming", "travel", "cooking",
    "news", "motivation", "other",
]

# ---------------------------------------------------------------------------
# Classification prompt
# ---------------------------------------------------------------------------

CLASSIFICATION_PROMPT = """Analyze this video transcript and classify it into EXACTLY ONE content category.

Available categories:
- sports: Sports commentary, highlights, game analysis, athletic events
- podcast: Long-form conversations, multiple speakers, casual discussion
- interview: One-on-one or panel Q&A, host asking questions
- tutorial: How-to, educational, step-by-step instructions, coding
- comedy: Stand-up, sketches, funny moments, roasts, pranks
- gaming: Gaming commentary, esports, walkthroughs, reactions
- travel: Travel vlogs, location reviews, adventure content
- cooking: Recipe videos, food reviews, cooking shows
- news: News reporting, current events, political commentary
- motivation: Motivational speeches, self-help, success stories, entrepreneurship
- other: Anything that doesn't fit the above

Also assess:
- density: low (filler-heavy) / medium / high (dense content)
- energy: calm / moderate / high (excitement level)
- speakers: single / duo / multiple

Respond ONLY with JSON:
{{"content_type": "...", "density": "...", "energy": "...", "speakers": "..."}}

Transcript sample:
{sample}"""


# ---------------------------------------------------------------------------
# Specialized editing prompts per content type
# ---------------------------------------------------------------------------

SPECIALIZED_PROMPTS: Dict[str, str] = {

    "sports": """You are a professional sports video editor at ESPN / Sky Sports.
You know that the best sports clips follow this structure:
1. BUILD-UP: Start 3-5 seconds before the key play begins (the attack, the shot, the drive)
2. THE MOMENT: The goal, the dunk, the knockout, the catch — the peak action
3. CELEBRATION: Include the full celebration, crowd reaction, commentator excitement
4. OPTIONAL REPLAY: If the commentator says "look at that again" or similar, include the replay

TIMING RULES for sports:
- Start BEFORE the attack begins (not mid-action)
- Never cut during a celebration — let it breathe
- Include commentator's peak excitement ("GOOOAL!", "UNBELIEVABLE!")
- If crowd roar continues, extend the clip
- End on a natural pause or transition to the next play

WHAT MAKES SPORTS CLIPS VIRAL:
- Impossible skill moments
- Last-second winners / buzzer beaters
- Emotional celebrations (tears, team hugs)
- Commentator losing composure
- Underdog victories
- Record-breaking moments""",

    "podcast": """You are a professional podcast clip editor at Spotify / Apple.
You know that the best podcast clips are COMPLETE THOUGHTS, not random moments.

STRUCTURE for great podcast clips:
1. CONTEXT: Start with the question or setup that leads to the payoff
2. THE MOMENT: The hot take, the revelation, the funny story
3. REACTION: Include the other person's reaction (laugh, shock, pushback)
4. LANDING: End after the thought completes — never mid-sentence

TIMING RULES for podcasts:
- Start with the question that provokes the interesting answer
- Never start mid-story — always include the setup
- End AFTER the punchline/reaction, not before it
- Include natural pauses — they add weight to statements
- If someone says "wait, what?" or laughs hard — keep going

WHAT MAKES PODCAST CLIPS VIRAL:
- Controversial opinions stated confidently
- Surprising personal revelations
- Genuinely funny moments (real laughs, not setups)
- "I've never told anyone this before" moments
- Heated disagreements between hosts
- Quotable one-liners""",

    "interview": """You are a professional interview editor at 60 Minutes / Joe Rogan.
The best interview clips capture a complete exchange that stands alone.

STRUCTURE:
1. THE QUESTION: Include the question that triggers the revealing answer
2. THE ANSWER: The full response — never truncate mid-thought
3. THE REACTION: Interviewer's response (if significant)
4. THE BUTTON: A clear endpoint — either silence, topic change, or summary

TIMING RULES:
- Always include the question before a great answer
- Never cut someone off mid-sentence
- Include meaningful pauses (they add drama)
- End on the final word of a complete thought
- If the interviewee gets emotional, let the moment breathe

WHAT MAKES INTERVIEW CLIPS VIRAL:
- Emotional vulnerability (tears, voice cracking)
- Surprising admissions or confessions
- Calling out another person by name
- "I've never said this publicly" moments
- Strong disagreement with conventional wisdom""",

    "tutorial": """You are a professional tutorial editor at Skillshare / MasterClass.
The best tutorial clips teach ONE complete concept that the viewer can immediately use.

STRUCTURE:
1. THE PROBLEM: Start by stating what you're solving (1-2 sentences)
2. THE SOLUTION: The step-by-step explanation
3. THE RESULT: Show or describe the outcome
4. THE TAKEAWAY: One sentence summary of what was learned

TIMING RULES:
- Start before the explanation begins (include the "here's how" moment)
- Never cut mid-instruction — always complete the step
- End after the result is shown or summarized
- Include "the trick is..." or "the key insight is..." moments fully

WHAT MAKES TUTORIAL CLIPS VIRAL:
- "I wish someone told me this sooner" tips
- Counter-intuitive techniques
- Before/after demonstrations
- Shortcuts that save significant time
- Common mistakes everyone makes""",

    "comedy": """You are a professional comedy editor at Netflix / Comedy Central.
Comedy clips live or die by their TIMING. The audience reaction IS the payoff.

STRUCTURE:
1. THE SETUP: Include enough context for the joke to land (but not too much)
2. THE PUNCHLINE: The joke, the roast, the callback
3. THE REACTION: Audience laughter, performer's reaction, or follow-up tag
4. OPTIONAL TAG: If the comedian adds a topper, include it

TIMING RULES:
- Start 2-3 sentences before the punchline (setup is essential)
- NEVER cut before or during audience laughter
- Include the performer's reaction to the laugh (they often add tags)
- End during the applause/laugh, not during the next setup
- If it's a callback to an earlier joke, include just enough context

WHAT MAKES COMEDY CLIPS VIRAL:
- Crowd-work moments (improv with audience)
- Roasts that hit perfectly
- Physical comedy with genuine reactions
- Callbacks that surprise the audience
- The comedian breaking character / corpsing""",

    "gaming": """You are a professional gaming editor at Faze / 100 Thieves.
Gaming clips need to capture the FULL arc of an exciting play.

STRUCTURE:
1. THE SETUP: Start as the play begins developing (the push, the flank)
2. THE PLAY: The clutch, the ace, the trickshot, the fail
3. THE REACTION: Player reaction (scream, celebration, rage)
4. OPTIONAL: Kill feed, scoreboard, or stat popup

TIMING RULES:
- Start 3-5 seconds before the action (the positioning, the callout)
- Never cut during the kill streak — let it complete
- Include the full reaction (gamers are expressive)
- End after the reaction calms down, not mid-celebration
- If it's a fail/rage moment, include the buildup of frustration

WHAT MAKES GAMING CLIPS VIRAL:
- Impossible clutches (1v4, 1v5)
- Trickshots and no-scopes
- Perfectly timed plays
- Rage and frustration (authentic reactions)
- Wholesome moments (helping teammates, sportsmanship)
- Unexpected fails at the worst possible time""",

    "travel": """You are a professional travel video editor at National Geographic.
Travel clips should transport the viewer to the location in under a minute.

STRUCTURE:
1. THE REVEAL: A stunning visual or surprising discovery
2. THE EXPERIENCE: What it feels like to be there
3. THE TIP: Practical advice or unique insight about the place
4. THE ENDING: A beautiful closing shot or memorable quote

TIMING RULES:
- Start with the most visually striking moment
- Include the creator's genuine reaction to seeing something amazing
- End on a high note — beautiful visual or inspiring statement
- Never cut during a scenic pan or drone shot

WHAT MAKES TRAVEL CLIPS VIRAL:
- Hidden gems nobody knows about
- "I can't believe this is real" moments
- Extreme contrasts (before/after, cheap/expensive)
- Local food reactions
- Dangerous or unusual experiences""",

    "cooking": """You are a professional cooking show editor at Bon Appétit / Tasty.
Cooking clips should showcase ONE satisfying technique or reveal.

STRUCTURE:
1. THE SETUP: What you're about to make or the problem you're solving
2. THE TECHNIQUE: The key cooking moment (flip, pour, reveal)
3. THE RESULT: The finished product or taste reaction
4. THE HOOK: A surprising tip or unexpected outcome

TIMING RULES:
- Start before the interesting technique begins
- Include satisfying ASMR moments (sizzle, crunch, pour)
- Never cut during a reveal (cross-section, first bite)
- End after the reaction to tasting

WHAT MAKES COOKING CLIPS VIRAL:
- Satisfying food reveals (cheese pull, cross-sections)
- Unexpected techniques
- Taste reactions (genuine surprise)
- Simple recipes that look complex
- Food fails that are entertaining""",

    "news": """You are a professional news editor at CNN / BBC.
News clips should deliver a complete story beat that informs and engages.

STRUCTURE:
1. THE HEADLINE: The key fact or development (first 3 seconds)
2. THE CONTEXT: Brief background on why this matters
3. THE DETAIL: The surprising or important specifics
4. THE IMPLICATION: What this means going forward

TIMING RULES:
- Start with the most newsworthy statement
- Never cut someone off during an important quote
- Include emotional reactions to major news
- End after the key point is made, not mid-explanation

WHAT MAKES NEWS CLIPS VIRAL:
- Breaking or unexpected developments
- Strong emotional reactions from reporters/subjects
- Confrontational moments in press conferences
- Statistics that shock
- Human interest angles""",

    "motivation": """You are a professional motivation/self-help editor at TED / Impact Theory.
Motivational clips should deliver a complete insight that changes perspective.

STRUCTURE:
1. THE HOOK: A bold statement or question that challenges assumptions
2. THE STORY: The personal experience that backs up the claim
3. THE LESSON: The actionable insight or mindset shift
4. THE BUTTON: A powerful closing line that resonates

TIMING RULES:
- Start with the most provocative/inspiring statement
- Include the full story arc (setup → struggle → breakthrough)
- Never cut before the lesson is delivered
- End on a powerful quote or moment of silence

WHAT MAKES MOTIVATION CLIPS VIRAL:
- Counter-intuitive success strategies
- Rags-to-riches moments
- Vulnerable confessions from successful people
- "The moment everything changed" stories
- Actionable advice that's immediately applicable""",

    "other": """You are an elite short-form video editor with experience across all genres.
Apply general viral content principles.

STRUCTURE:
1. THE HOOK: First 3 seconds must grab attention
2. THE BODY: Deliver on the hook's promise
3. THE PAYOFF: Satisfying conclusion or twist
4. THE END: Clean exit that leaves viewer wanting more

TIMING RULES:
- Always start with the most engaging moment
- Never cut mid-sentence or mid-action
- Include reactions and consequences
- End on a high note or cliffhanger

WHAT MAKES CLIPS VIRAL:
- Surprise and novelty
- Emotional resonance
- Relatability
- Shareability (would someone tag a friend?)
- Rewatch value""",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_content(
    transcript: Dict,
    llm_fn: LLMFn,
    audio_profile: Optional[object] = None,
    motion_profile: Optional[object] = None,
) -> Dict[str, str]:
    """Classify video content type using transcript + optional signals.

    Uses the LLM to analyze a transcript sample and determine the
    single best content category.

    Args:
        transcript: Full transcript with segments.
        llm_fn: LLM callable for classification.
        audio_profile: Optional AudioEnergyProfile for additional context.
        motion_profile: Optional MotionProfile for additional context.

    Returns:
        Dict with keys: content_type, density, energy, speakers.
    """
    import json
    import re

    segments = transcript.get("segments", [])
    sample = " ".join(s["text"] for s in segments[:30])[:4000]

    # Add signal hints to help classification
    hints = ""
    if audio_profile and hasattr(audio_profile, "mean_rms"):
        if audio_profile.mean_rms > 0.15:
            hints += "\n[Audio: HIGH energy, likely sports/gaming/comedy]"
        elif audio_profile.silence_ratio > 0.3:
            hints += "\n[Audio: Many silent gaps, likely tutorial/interview]"

    if motion_profile and hasattr(motion_profile, "mean_motion"):
        if motion_profile.mean_motion > 0.3:
            hints += "\n[Video: HIGH motion, likely sports/gaming/travel]"
        elif motion_profile.mean_motion < 0.05:
            hints += "\n[Video: VERY LOW motion, likely podcast/interview/tutorial]"

    prompt = CLASSIFICATION_PROMPT.format(sample=sample + hints)

    try:
        raw = llm_fn(prompt)
        # Parse JSON response
        text = raw.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            result = json.loads(text[start:end + 1])
        else:
            result = json.loads(text)

        # Validate content_type
        ct = result.get("content_type", "other").lower().strip()
        if ct not in CONTENT_TYPES:
            ct = "other"
        result["content_type"] = ct

        return result
    except Exception as e:
        logger.warning("Content classification failed: %s — defaulting to 'other'", e)
        return {
            "content_type": "other",
            "density": "medium",
            "energy": "moderate",
            "speakers": "single",
        }


def get_specialized_prompt(content_type: str) -> str:
    """Get the specialized editing prompt for a content type.

    Args:
        content_type: One of the supported content types.

    Returns:
        The full specialized editing prompt string.
    """
    return SPECIALIZED_PROMPTS.get(content_type, SPECIALIZED_PROMPTS["other"])
