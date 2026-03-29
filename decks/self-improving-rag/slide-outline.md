# Self-Improving RAG

## Meta
- **Topic**: Ralphthon Seoul mid-presentation for Self-Improving RAG
- **Target Audience**: Ralphthon Seoul judges, mentors, and peer builders
- **Tone/Mood**: Sharp, technical, credible, and demo-oriented
- **Slide Count**: 5 slides
- **Aspect Ratio**: 16:9

## Slide Composition

### Slide 1 - Cover
- **Type**: Cover
- **Title**: Self-Improving RAG
- **Subtitle**: A system that diagnoses weak RAG pipelines, applies code-level improvements, and re-evaluates until answer quality improves
- **Supporting Info**:
  - Team: SELF_RALPH
  - Builder: Sean Lee
  - GitHub: https://github.com/iqhubco/self-improving-rag

### Slide 2 - Problem
- **Type**: Content
- **Title**: RAG Accuracy Breaks in Slow, Expensive Ways
- **Key Message**: Enterprise teams know their RAG quality is weak, but identifying the root cause and improving it takes too much manual trial and error.
- **Details**:
  - Target user: enterprises struggling with RAG accuracy on large document collections
  - Frequency: this happens every day in production and internal knowledge systems
  - Pain: manual experiments across chunking, indexing, retrieval, and prompting are slow and hard to compare
  - Proof story: a customer-facing app team prepared a golden dataset but still needed a way to improve architecture without manually running and reflecting every experiment

### Slide 3 - Solution
- **Type**: Diagram
- **Title**: The System Improves the RAG Stack by Itself
- **Key Message**: Once a dataset is uploaded, the product continuously indexes, evaluates, diagnoses, changes code, and runs the loop again.
- **Details**:
  - User uploads dataset
  - Corpus is indexed into OpenSearch
  - Evaluation runs against a golden dataset / quality metric
  - The system identifies key weaknesses and applies code changes
  - The cycle repeats until the metrics improve

### Slide 4 - Ralph Capability
- **Type**: Content
- **Title**: Built with Rapid Code-Test-Fix Loops
- **Key Message**: We treated Ralph as an active engineering workflow, not just a coding assistant.
- **Details**:
  - AI stack used: Claude Code, Opus 4.6, OpenSearch
  - Working method: rapid code-test-fix loops with AI agents
  - Why it matters: the same operating model behind our team workflow also matches the product idea of continuous evaluation and improvement
  - Signal of seriousness: fast iteration with evaluation feedback instead of one-shot prototyping

### Slide 5 - Current Progress
- **Type**: Closing
- **Title**: Almost Ready for Demo
- **Message**: The core self-improving loop is in place, and we are preparing a live demo of automatic indexing, evaluation, diagnosis, and improvement.
