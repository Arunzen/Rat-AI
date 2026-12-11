from collections import Counter

from scripts.generate_linkedin import build_prompt, clean_generated, has_artefacts, split_of


def test_has_artefacts_flags_leftover_chatbot_text_only():
    assert has_artefacts("Join us at [Your Company Name] today.")
    assert has_artefacts("Great post.\n\nWrite a LinkedIn post as a HR leader about remote work.")
    assert has_artefacts("Tips below. This post invites engagement and emphasizes the designer's role.")
    assert not has_artefacts("I wrote this post after a hard week. Here are 3 lessons.")


def test_has_artefacts_flags_any_bracketed_placeholder():
    for leftover in ("[Company Name]", "[Mentor's Name]", "[Name]", "[Company X]", "[number]", "[his/her]",
                     "[Word Count: 80]", "[Image: A vibrant interface]", "[End of Post]"):
        assert has_artefacts(f"Proud to share that I joined {leftover} this month as a data lead."), leftover
    assert not has_artefacts("Five lessons (and one mistake) from my first year as a manager.")


def test_build_prompt_is_deterministic_per_item():
    assert build_prompt("llama3.2:3b", 7) == build_prompt("llama3.2:3b", 7)
    assert build_prompt("llama3.2:3b", 7) != build_prompt("llama3.2:3b", 8)


def test_build_prompt_carries_its_spec():
    spec = build_prompt("qwen2.5:3b", 0)
    assert {"genre", "topic", "role", "length", "tone", "prompt"} <= set(spec)
    assert spec["topic"] in spec["prompt"] and "LinkedIn" in spec["prompt"]


def test_clean_strips_preamble_markdown_and_quotes():
    raw = 'Here\'s a LinkedIn post for you:\n\n"**Big news!** I just joined Acme as a data lead.\n\n### What I learned\n- Listen first"'
    assert clean_generated(raw) == "Big news! I just joined Acme as a data lead.\n\nWhat I learned\n- Listen first"


def test_clean_strips_chatbot_trailers_and_placeholders():
    raw = ("Proud of this team. #Leadership\n\n—[Your Name], Product Manager\n\n(Word Count: 112)\n\n"
           "Feel free to tweak it to better fit your personal story and tone!")
    assert clean_generated(raw) == "Proud of this team. #Leadership"


def test_clean_strips_placeholder_signature_block():
    raw = "Let's keep pushing forward together.\n\nBest,\n[Your Name]\nOperations Lead"
    assert clean_generated(raw) == "Let's keep pushing forward together."


def test_clean_strips_placeholders_but_keeps_hashtags_after_them():
    raw = "Excited to join!\n\nBest,\n\n[Your Name]\n[Your University]\n\n#Fintech #NewBeginnings"
    assert clean_generated(raw) == "Excited to join!\n\n#Fintech #NewBeginnings"


def test_clean_keeps_real_call_to_action():
    raw = "Big lessons this year.\n\nFeel free to share your own stories in the comments!"
    assert clean_generated(raw) == raw


def test_clean_drops_trailing_note_line():
    raw = 'Grateful for my mentors. #Growth"\n\n(Note: Ensure your name and university are included.)'
    assert clean_generated(raw) == "Grateful for my mentors. #Growth"


def test_split_is_stable_and_roughly_70_15_15():
    assert split_of("gen_x_0001") == split_of("gen_x_0001")
    counts = Counter(split_of(f"gen_m_{i:04d}") for i in range(3000))
    assert set(counts) == {"train", "val", "test"}
    assert 0.65 < counts["train"] / 3000 < 0.75 and 0.11 < counts["test"] / 3000 < 0.19
