# 🎵 ASAL Music Evolution System - Usage Guide

## 📋 **Command Line Arguments**

### **Core Arguments:**

```bash
python main.py [OPTIONS]
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--mode` | choice | `onboard` | **System operation mode** (see modes below) |
| `--batch-size` | int | `50` | **Number of clips to generate** in one batch |
| `--duration` | int | `15` | **Length of each clip** in seconds |
| `--config` | path | None | **Custom config file** (JSON format) |
| `--output-dir` | path | `output` | **Where to save** generated files |
| `--synthetic-only` | flag | False | **Testing mode** - use basic synthesis only |

---

## 🎯 **System Modes Explained**

### **1. `--mode onboard` (Default)**
**🎓 First-time setup and taste learning**

```bash
python main.py --mode onboard
```

**What it does:**
- 🎤 **Interactive questionnaire** - asks about your music preferences
- 🎵 **Generates 5 seed clips** based on your answers
- ⭐ **Rating session** - you rate clips 1-5 to train taste model
- 🧠 **Creates taste vector** - mathematical representation of your preferences
- 💾 **Saves profile** - stores your taste for future use

**Use when:**
- First time running the system
- Want to retrain your taste profile
- System says "no taste profile found"

---

### **2. `--mode nightly`**
**🌙 Autonomous evolution cycle (the main event!)**

```bash
python main.py --mode nightly --batch-size 20
```

**What it does:**
- 🎯 **Loads your taste profile** from previous onboarding
- 📝 **Gets prompts from queue** (your custom prompts or evolved ones)
- 🎵 **Generates batch of clips** (default 50, customize with `--batch-size`)
- 🔬 **Analyzes each clip** - extracts features, CLAP embeddings
- ⚖️ **Scores clips** - taste fit + novelty + quality
- 🗺️ **Updates MAP-Elites archive** - places elite clips in behavioral grid
- 💾 **Saves everything** - audio files, database, embeddings
- 📊 **Creates generation summary** - statistics and best clips

**This is the core ASAL loop!** Run this regularly for evolution.

**Use when:**
- You want to generate new music
- Running overnight evolution cycles
- Exploring the musical space

---

### **3. `--mode review`**
**☕ Morning review and feedback session**

```bash
python main.py --mode review
```

**What it does:**
- 🎧 **Shows latest clips** from recent nightly runs  
- ⭐ **Interactive rating** - rate clips, mark favorites/dislikes
- 💬 **Collects text feedback** - "more energetic", "less bright", etc.
- 🧠 **Updates taste profile** - adapts to your feedback
- 📝 **Plans next prompts** - LLM creates prompts for next nightly run
- 📈 **Shows evolution stats** - archive coverage, diversity metrics

**Use when:**
- After running nightly mode
- Want to guide evolution direction
- Need to update your taste preferences

---

### **4. `--mode continuous`**
**🔄 Non-stop evolution with periodic feedback**

```bash
python main.py --mode continuous
```

**What it does:**
- 🔄 **Runs nightly cycles repeatedly**
- ⏰ **Periodic review sessions** - asks for feedback every few cycles
- 📈 **Long-term evolution** - continuously explores and improves
- 🛑 **Ctrl+C to stop** gracefully

**Use when:**
- Want to run evolution for hours/days
- Experimenting with long-term musical evolution
- Research and exploration mode

---

## 🔢 **Batch Size Guide**

The `--batch-size` controls how many clips are generated in one cycle:

| Batch Size | Time | Use Case | Archive Impact |
|------------|------|----------|----------------|
| `5-10` | **~5-15 min** | 🧪 **Testing, quick experiments** | Slow archive filling |
| `20-30` | **~30-60 min** | 🎯 **Regular use, daily sessions** | Good exploration pace |
| `50-100` | **~2-4 hours** | 🚀 **Serious evolution, overnight** | Rapid archive expansion |
| `200+` | **~8+ hours** | 🔬 **Research, massive exploration** | Archive saturation |

**Performance tips:**
- **Synthetic mode**: Can handle 100+ easily
- **Real AI models**: Start with 10-20, GPU-dependent
- **First runs**: Use smaller batches to test your setup

---

## 🎛️ **Advanced Usage Examples**

### **Quick Test Session:**
```bash
# Fast test with synthetic generation
python main.py --mode nightly --batch-size 5 --duration 10 --synthetic-only
```

### **Serious Overnight Evolution:**
```bash
# Full power overnight run
python main.py --mode nightly --batch-size 50 --duration 15
```

### **Custom Configuration:**
```bash
# Use custom settings
python main.py --mode nightly --config my_config.json --output-dir ~/music_evolution
```

### **Long Clips Exploration:**
```bash
# Generate longer, more detailed clips
python main.py --mode nightly --batch-size 10 --duration 30
```

---

## 🎵 **Typical Workflow**

### **Day 1 - Setup:**
```bash
# 1. Learn your taste (10-15 minutes)
python main.py --mode onboard

# 2. First generation (30 minutes)  
python main.py --mode nightly --batch-size 20
```

### **Day 2+ - Evolution Cycle:**
```bash
# Morning: Review yesterday's clips (10 minutes)
python main.py --mode review

# Evening: Generate new batch (overnight)
python main.py --mode nightly --batch-size 50
```

### **Weekend - Deep Exploration:**
```bash
# Long continuous evolution
python main.py --mode continuous
```

---

## 📊 **What Each Mode Produces**

| Mode | Files Created | Database Updates | User Interaction |
|------|---------------|------------------|------------------|
| **onboard** | 5 seed clips | Taste profile | High (questions + ratings) |
| **nightly** | Batch of clips | Archive + embeddings | None (autonomous) |
| **review** | None | Updated taste profile | Medium (rating session) |
| **continuous** | Many batches | Continuous updates | Periodic reviews |

---

## 🎯 **Pro Tips**

1. **Start small**: Use `--batch-size 10` until you understand the system
2. **Synthetic testing**: Always test with `--synthetic-only` first
3. **Regular reviews**: Run `review` mode after every few `nightly` runs
4. **Custom prompts**: Use `add_custom_prompts.py` to seed specific ideas
5. **Monitor space**: Large batches create many audio files
6. **Backup archives**: Your taste profile and archive are valuable!

---

## 🔧 **Troubleshooting**

| Problem | Solution |
|---------|----------|
| "No taste vector found" | Run `--mode onboard` first |
| Generation fails | Try `--synthetic-only` mode |
| Out of memory | Reduce `--batch-size` |
| Takes too long | Use shorter `--duration` |
| No CLAP model | Install with `pip install transformers` |

The system is designed for **iterative evolution** - each cycle builds on the previous one to create increasingly sophisticated music that matches your taste! 🎶