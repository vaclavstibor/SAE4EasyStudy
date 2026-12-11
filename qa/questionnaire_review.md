# Questionnaire review: everything a participant reads or answers

Status: generated from `qa/configs/study_s_t_c.json` and the files the app serves. PROPOSED, NOT APPROVED. Regenerate with `python qa/export_questionnaire.py`; do not edit by hand.

Study keys that change what is shown: selection_scope `every_list`, goal_scope `study`, final_comparison_format `best_worst` (this file shows both formats), grid_rows 2 (10 columns for 20 movies), allow_finish_early False, click_history_editable True.

## 1. Intro and consent

#### Movie recommendation study

Interactive Recommendation Study

Estimated time: about 30 to 35 minutes Minimum browser window: 1280x600 3 rounds and a final list per approach Questionnaire included


#### What is this study about?

You will try three approaches to getting movie recommendations, one after the other. Each approach has its own way of telling the system what you want. The approaches are called Approach A, Approach B and Approach C.


#### What will you do?

- Select a few movies you like so the system knows your starting taste.
- Write down one short goal. It is the same for all three approaches.
- For each approach: work through three rounds of steering and a final list. On every list, first select the movies you would consider watching, then tell the system how to change the next list. On the final list, you only select.
- After each approach, answer a short questionnaire about it.
- At the end, choose the best and the worst approach in a few questions.
There are no right or wrong answers. It takes about 30 to 35 minutes. Please do the study in one go, on a computer, without help from others.


#### Informed consent

Please check the informed consent declaration and only continue with the study if you agree with it:

- I familiarized myself with the aim and targets of the research project and I do not mind to contribute on it (e.g., the research topic does not go against my beliefs etc.). I agree that authors of the project may utilize my (anonymous) responses and my demographic data while presenting research outcomes - e.g. in scientific papers. I do not require any monetary compensation for my participation in the research.
- We (study authors) will never publish data that could breach your identity (we do not have such data anyway:-). We also neither share your contact details to third parties nor disclose it publicly. In the prospective paper, we would like to publish an anonymized dataset of user responses. The dataset should contain following information:
- randomly generated ID of the participant (i.e. UID = 468201)
- demographic data of the participant (e.g., age group, education, movie consumption frequency)
- participant's interactions (clicks, steering settings)
- participant's responses to questionnaires
- In the released dataset, there will be no mapping between the ID of the user and their true identity (we do not have such data anyway).
- You can stop your participation at any time (just close the browser window:-).
- You can always revert your consent to use your data - just write to us an email with your details (your participant code, shown on this page and on the final page, time when you started participation etc.).
- Any disputes (hopefully, none should arise:-) will be governed by the law and jurisdiction of Czech Republic.
Your participant code: (a code is shown here)

Confirmation required before you can continue

- tick box (must be ticked to continue): I have read the informed consent and I agree to participate in this study.
By clicking Continue, you give your consent to take part in this study as described above.

Continue


#### Minimum screen resolution required

This study needs a browser window of at least 1280 x 600 pixels. Please make the window larger, or zoom out (Ctrl and minus; on a Mac, Cmd and minus). On a phone or tablet, please switch to a laptop or desktop computer.

The consent text above is the direct-recruitment version; the Prolific version differs in the compensation and the withdrawal sentence (service/channel.py).

## 2. Goal page

### goal_scope study (default): asked once before the first block

#### Your goal

Tell us in a few words what you want from movie recommendations. You will keep this goal through the whole study.

- **Your goal**
  - free text (required, at most 200 characters, placeholder: Describe in a few words what you feel like watching)
  - field `goal`
A sentence is enough (at most 200 characters). You will see it again in the questionnaires. (0 / 200)

Continue

### goal_scope block (earlier behaviour): asked before each block

#### Approach A

Before you start, tell us in a few words what you want from the recommendations in this part.

- **Your goal for this approach**
  - free text (required, at most 200 characters, placeholder: Describe in a few words what you feel like watching)
  - field `goal`
A sentence is enough (at most 200 characters). You will see it again in the questionnaire. (0 / 200)

Continue

## 3. Questionnaire after each block

Shown after each of the three blocks, with the approach's neutral label (A, B or C) and the participant's one goal.

#### Questionnaire for Approach A

Please rate your experience with Approach A. (1 = Strongly disagree ... 7 = Strongly agree)


**Recommendation quality**

- **The recommendations matched my movie preferences.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `p1a_accuracy`
- **The system suggested interesting movies I would not have found on my own.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `p1b_novelty`
- **The recommended movies were sufficiently diverse (not all very similar).**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `p1c_diversity`
Your goal: (the goal the participant wrote)

- **The final list met the goal I stated.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `g1_goal_met`

**Control**

- **I felt I had meaningful control over what was recommended to me.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `p2a_control`
- **Over successive iterations, the recommendations got closer to what I wanted.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `p2b_convergence`
- **When the recommendations were not right, I could correct them easily.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `p2d_correction_ease`

**Ease of use**

- **This interface is easy to use.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `e1_easy_to_use`
- **I quickly understood how to change the recommendations.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `e2_quick_understanding`
- **This interface's capabilities meet my requirements.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `e3_capabilities`
- **The names of the concepts were clear to me.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `x1_concepts_clear`

**Overall**

- **Overall, I am satisfied with this recommendation approach.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `p5a_satisfaction`
- **The recommender system provided many tips on interesting computer games.**
  - choose one: 1 to 7 (required)
  - anchors: 1 = Strongly disagree; 4 = Indifferent; 7 = Strongly agree
  - field `p_attention_check`

## 4a. Final questionnaire, comparison format `best_worst`

Block labels A, B, C are the participant's random mapping to S, T, C; the recall aid below uses invented movies.

#### Final questionnaire

Here are the movies you selected in each approach.

Your goal: (the participant's one goal)


#### Approach A

You steered by moving sliders.

Round 1 · Example Movie One

Final list · Example Movie Two


#### Approach B

You steered by typing a request.

You did not select a movie in this part.


#### Approach C

You steered by marking movies as more or less like this.

Round 2 · Example Movie Three


**Which approach?**

Each topic has two short questions. The second one shows only the two approaches you did not choose first.

- **Which approach did you prefer overall?**
  - choose one (required): Approach A [A]; Approach B [B]; Approach C [C]
  - field `r1_preference_best`
- **Which approach did you prefer the least?**
  - choose one (required): Approach A [A]; Approach B [B]; Approach C [C]
  - field `r1_preference_worst`
- **Which approach gave you the best recommendations?**
  - choose one (required): Approach A [A]; Approach B [B]; Approach C [C]
  - field `r2_better_recs_best`
- **Which approach gave you the worst recommendations?**
  - choose one (required): Approach A [A]; Approach B [B]; Approach C [C]
  - field `r2_better_recs_worst`
- **Which approach gave you the most control over the recommendations?**
  - choose one (required): Approach A [A]; Approach B [B]; Approach C [C]
  - field `r3_more_control_best`
- **Which approach gave you the least control over the recommendations?**
  - choose one (required): Approach A [A]; Approach B [B]; Approach C [C]
  - field `r3_more_control_worst`
- **Which approach was the easiest to use?**
  - choose one (required): Approach A [A]; Approach B [B]; Approach C [C]
  - field `r4_easier_best`
- **Which approach was the hardest to use?**
  - choose one (required): Approach A [A]; Approach B [B]; Approach C [C]
  - field `r4_easier_worst`

**About the study**

- **Do you know the author of this study personally?**
  - choose one (required): Yes [yes]; No [no]
  - field `know_author`
- **What do you think this study was testing?**
  - free text (required, at most 500 characters, placeholder: In your own words)
  - field `h_purpose_text`

**About you**

- **Age band**
  - choose one from a list (required): 18-24; 25-34; 35-44; 45-54; 55-64; 65 or older; Prefer not to say
  - field `demo_age_band`
- **Field of study or work**
  - choose one from a list (required): Computer science / IT; Engineering; Natural sciences / mathematics; Health / medicine; Business / economics / law; Social sciences; Humanities / arts / media; Education; Other; Prefer not to say
  - field `demo_field`
- **How familiar are you with movies in general?**
  - choose one: 1 to 5 (required)
  - anchors: Rarely watch movies / Movie enthusiast
  - field `demo_movie_familiarity`

**Comment**

- **Anything else you would like to tell us? (optional)**
  - free text (optional, at most 1000 characters, placeholder: (optional))
  - field `comment_text`

## 4b. Final questionnaire, comparison format `ranking`

Block labels A, B, C are the participant's random mapping to S, T, C; the recall aid below uses invented movies.

#### Final questionnaire

Here are the movies you selected in each approach.

Your goal: (the participant's one goal)


#### Approach A

You steered by moving sliders.

Round 1 · Example Movie One

Final list · Example Movie Two


#### Approach B

You steered by typing a request.

You did not select a movie in this part.


#### Approach C

You steered by marking movies as more or less like this.

Round 2 · Example Movie Three


**Which approach?**

For each question, give every approach a different place: 1st is the best.

Please give each approach a different place in every question (1st, 2nd and 3rd).

1st2nd3rdApproach A

- **Rank the approaches by how much you preferred them overall.**
  - choose one: 1 to 3 (required)
  - field `r1_preference_A`
Approach B

- **r1_preference: place for Approach B**
  - choose one: 1 to 3 (required)
  - field `r1_preference_B`
Approach C

- **r1_preference: place for Approach C**
  - choose one: 1 to 3 (required)
  - field `r1_preference_C`
1st2nd3rdApproach A

- **Rank the approaches by how good their recommendations were.**
  - choose one: 1 to 3 (required)
  - field `r2_better_recs_A`
Approach B

- **r2_better_recs: place for Approach B**
  - choose one: 1 to 3 (required)
  - field `r2_better_recs_B`
Approach C

- **r2_better_recs: place for Approach C**
  - choose one: 1 to 3 (required)
  - field `r2_better_recs_C`
1st2nd3rdApproach A

- **Rank the approaches by how much control they gave you over the recommendations.**
  - choose one: 1 to 3 (required)
  - field `r3_more_control_A`
Approach B

- **r3_more_control: place for Approach B**
  - choose one: 1 to 3 (required)
  - field `r3_more_control_B`
Approach C

- **r3_more_control: place for Approach C**
  - choose one: 1 to 3 (required)
  - field `r3_more_control_C`
1st2nd3rdApproach A

- **Rank the approaches by how easy they were to use.**
  - choose one: 1 to 3 (required)
  - field `r4_easier_A`
Approach B

- **r4_easier: place for Approach B**
  - choose one: 1 to 3 (required)
  - field `r4_easier_B`
Approach C

- **r4_easier: place for Approach C**
  - choose one: 1 to 3 (required)
  - field `r4_easier_C`

**About the study**

- **Do you know the author of this study personally?**
  - choose one (required): Yes [yes]; No [no]
  - field `know_author`
- **What do you think this study was testing?**
  - free text (required, at most 500 characters, placeholder: In your own words)
  - field `h_purpose_text`

**About you**

- **Age band**
  - choose one from a list (required): 18-24; 25-34; 35-44; 45-54; 55-64; 65 or older; Prefer not to say
  - field `demo_age_band`
- **Field of study or work**
  - choose one from a list (required): Computer science / IT; Engineering; Natural sciences / mathematics; Health / medicine; Business / economics / law; Social sciences; Humanities / arts / media; Education; Other; Prefer not to say
  - field `demo_field`
- **How familiar are you with movies in general?**
  - choose one: 1 to 5 (required)
  - anchors: Rarely watch movies / Movie enthusiast
  - field `demo_movie_familiarity`

**Comment**

- **Anything else you would like to tell us? (optional)**
  - free text (optional, at most 1000 characters, placeholder: (optional))
  - field `comment_text`

## 5. Response formats

| Item group | Format | Stored as |
| --- | --- | --- |
| Block questionnaire | 7-point agreement scale, anchors Strongly disagree / Indifferent / Strongly agree | `approach-questionnaire` answers, field names above |
| Attention check in the block questionnaire | one item, passes on 1 to 3 | same event, `p_attention_check` |
| Comparison, best_worst (default) | two single choices per topic: the approach chosen most, then the approach chosen least among the other two | raw `<topic>_best`, `<topic>_worst`; derived order in `rank_conditions` and `rank_pairwise` (best = 1, middle = 2, worst = 3, no ties) |
| Comparison, ranking (earlier) | each approach a different place 1 to 3, per topic | `<topic>_<label>`, `rank_conditions`, `rank_pairwise` |
| Demographics, purpose, comment | choices and free text | `final-questionnaire` answers |
| Study goal | free text, at most 200 characters | `study-goal` (goal_scope study) or `goal-text` per block (goal_scope block) |

