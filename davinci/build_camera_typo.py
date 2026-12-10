"""Generates CameraTypo3D.setting, a DaVinci Resolve Fusion title macro.

Type a sentence; each word sits in 3D space and a Camera3D pushes in on
each word in turn, sliding right to the next one.
"""
import pathlib

MAX_WORDS = 12
CAM = "CTT_Cam"
OUT = pathlib.Path(__file__).with_name("CameraTypo3D.setting")

# ---------- Lua (colon) expressions, evaluated on the camera itself ----------
SPLIT = ("local s=self:GetInput('Words') or ''; local w={}; "
         "for x in string.gmatch(s,'%S+') do w[#w+1]=x end; ")


def word_expr(k):
    return ":" + SPLIT + f"return Text(w[{k}] or '')"


def pos_expr(k):
    return (":" + SPLIT +
            "local lw=(self:GetInput('LetterWidth') or 0.6)*(self:GetInput('TextSize') or 0.5); "
            "local g=(self:GetInput('WordGap') or 1)*lw; "
            f"if #w<{k} then return 0 end; "
            "local c=string.len(w[1])*lw/2; "
            f"for i=2,{k} do c=c+string.len(w[i-1])*lw/2+g+string.len(w[i])*lw/2 end; "
            "return c")


def dist_expr(k):
    return (":" + SPLIT +
            "local lw=(self:GetInput('LetterWidth') or 0.6)*(self:GetInput('TextSize') or 0.5); "
            "local m=self:GetInput('MinLetters') or 3; "
            f"if #w<{k} then return 1 end; "
            f"return math.max(string.len(w[{k}]),m)*lw*(self:GetInput('Distance') or 3.5)")


COUNT_EXPR = ":" + SPLIT + "return #w"


def chain(prefix, idx_expr):
    """iif chain picking prefix1..prefixN by a 0-based index."""
    out = f"{CAM}.{prefix}{MAX_WORDS}"
    for k in range(MAX_WORDS - 1, 0, -1):
        out = f"iif({idx_expr}<{k - 0.5}, {CAM}.{prefix}{k}, {out})"
    return out


C = CAM
SIMPLE = {
    "WIdx": f"max(min(floor(time/max({C}.FramesPerWord,1)), {C}.NWords-1), 0)",
    "Phase": (f"iif({C}.WIdx >= {C}.NWords-1, 0, min(max((time - {C}.WIdx*{C}.FramesPerWord"
              f" - ({C}.FramesPerWord - {C}.MoveFrames))/max({C}.MoveFrames,1), 0), 1))"),
    "Ease": f"{C}.Phase*{C}.Phase*(3-2*{C}.Phase)",
    "Intro": (f"iif({C}.IntroFrames<1, 1, 1 + {C}.IntroZoom*(1 - "
              f"min(max(time/{C}.IntroFrames,0),1)*min(max(time/{C}.IntroFrames,0),1)"
              f"*(3-2*min(max(time/{C}.IntroFrames,0),1))))"),
    "PA": chain("P", f"{C}.WIdx"),
    "PB": chain("P", f"{C}.WIdx+1"),
    "DA": chain("D", f"{C}.WIdx"),
    "DB": chain("D", f"{C}.WIdx+1"),
}
CAM_X = f"{C}.PA + ({C}.PB-{C}.PA)*{C}.Ease"
CAM_Z = (f"({C}.DA + ({C}.DB-{C}.DA)*{C}.Ease)*(1 + {C}.PullBack*4*{C}.Phase*(1-{C}.Phase))"
         f"*{C}.Intro")
CAM_RY = f"-{C}.Tilt*4*{C}.Phase*(1-{C}.Phase)"


def q(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def num_ctrl(name, label, default, lo, hi, page="Typography", integer=False, extra=""):
    return (f"\t\t\t\t\t{name} = {{ LINKS_Name = {q(label)}, LINKID_DataType = \"Number\", "
            f"INPID_InputControl = \"SliderControl\", INP_Default = {default}, "
            f"INP_MinScale = {lo}, INP_MaxScale = {hi}, "
            f"{'INP_Integer = true, ' if integer else ''}{extra}ICS_ControlPage = {q(page)}, }},\n")


def text_ctrl(name, label, page, lines=1):
    return (f"\t\t\t\t\t{name} = {{ LINKS_Name = {q(label)}, LINKID_DataType = \"Text\", "
            f"INPID_InputControl = \"TextEditControl\", TEC_Lines = {lines}, "
            f"ICS_ControlPage = {q(page)}, }},\n")


# ---------------- user controls (published to the Inspector) ----------------
USER = [
    ("FramesPerWord", "Frames Per Word", 18, 4, 60, True),
    ("MoveFrames", "Slide Frames", 8, 1, 30, True),
    ("IntroFrames", "Intro Push-In Frames", 10, 0, 40, True),
    ("IntroZoom", "Intro Push-In Amount", 1.5, 0, 5, False),
    ("TextSize", "Text Size", 0.5, 0.1, 2, False),
    ("Distance", "Camera Distance", 3.5, 0.5, 10, False),
    ("PullBack", "Pull Back On Slide", 0.5, 0, 2, False),
    ("Tilt", "Camera Swing (deg)", 6, -30, 30, False),
    ("LetterWidth", "Letter Width (spacing calc)", 0.6, 0.2, 1.5, False),
    ("WordGap", "Word Gap (letters)", 1, 0, 5, False),
    ("MinLetters", "Min Letters For Zoom", 3, 1, 10, False),
]
INTERNAL = ["WIdx", "Phase", "Ease", "Intro", "PA", "PB", "DA", "DB", "NWords"]

uc = text_ctrl("Words", "Text", "Typography", lines=3)
for name, label, d, lo, hi, integer in USER:
    uc += num_ctrl(name, label, d, lo, hi, integer=integer)
for name in INTERNAL:
    uc += num_ctrl(name, name, 0, -100, 100, page="Internal")
for k in range(1, MAX_WORDS + 1):
    uc += text_ctrl(f"W{k}", f"Word {k}", "Internal")
    uc += num_ctrl(f"P{k}", f"Pos {k}", 0, -100, 100, page="Internal")
    uc += num_ctrl(f"D{k}", f"Dist {k}", 1, 0, 100, page="Internal")

cam_inputs = "\t\t\t\t\tWords = Input { Value = \"MAKE IT HAPPEN TODAY\", },\n"
for name, _l, d, *_ in USER:
    cam_inputs += f"\t\t\t\t\t{name} = Input {{ Value = {d}, }},\n"
cam_inputs += f"\t\t\t\t\tNWords = Input {{ Value = 0, Expression = {q(COUNT_EXPR)}, }},\n"
for name, e in SIMPLE.items():
    cam_inputs += f"\t\t\t\t\t{name} = Input {{ Value = 0, Expression = {q(e)}, }},\n"
for k in range(1, MAX_WORDS + 1):
    cam_inputs += f"\t\t\t\t\tW{k} = Input {{ Value = \"\", Expression = {q(word_expr(k))}, }},\n"
    cam_inputs += f"\t\t\t\t\tP{k} = Input {{ Value = 0, Expression = {q(pos_expr(k))}, }},\n"
    cam_inputs += f"\t\t\t\t\tD{k} = Input {{ Value = 1, Expression = {q(dist_expr(k))}, }},\n"
cam_inputs += f"\t\t\t\t\t[\"Transform3DOp.Translate.X\"] = Input {{ Value = 0, Expression = {q(CAM_X)}, }},\n"
cam_inputs += f"\t\t\t\t\t[\"Transform3DOp.Translate.Z\"] = Input {{ Value = 2, Expression = {q(CAM_Z)}, }},\n"
cam_inputs += f"\t\t\t\t\t[\"Transform3DOp.Rotate.Y\"] = Input {{ Value = 0, Expression = {q(CAM_RY)}, }},\n"

# ---------------- word nodes ----------------
tools = ""
for k in range(1, MAX_WORDS + 1):
    font = ""
    if k > 1:
        font = ("\t\t\t\t\tFont = Input { Expression = \"CTT_Word1.Font\", },\n"
                "\t\t\t\t\tStyle = Input { Expression = \"CTT_Word1.Style\", },\n")
    else:
        font = ("\t\t\t\t\tFont = Input { Value = \"Arial\", },\n"
                "\t\t\t\t\tStyle = Input { Value = \"Bold\", },\n")
    tools += f"""\t\t\t\tCTT_Word{k} = Text3D {{
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tStyledText = Input {{ Value = "", Expression = "{CAM}.W{k}", }},
\t\t\t\t\t\tSize = Input {{ Value = 0.5, Expression = "{CAM}.TextSize", }},
\t\t\t\t\t\t["Transform3DOp.Translate.X"] = Input {{ Value = 0, Expression = "{CAM}.P{k}", }},
{font.replace(chr(9)*5, chr(9)*6)}\t\t\t\t\t}},
\t\t\t\t\tViewInfo = OperatorInfo {{ Pos = {{ 0, {k * 33} }} }},
\t\t\t\t}},
"""

merge_inputs = "".join(
    f"\t\t\t\t\t\tSceneInput{k} = Input {{ SourceOp = \"CTT_Word{k}\", Source = \"Output\", }},\n"
    for k in range(1, MAX_WORDS + 1))
merge_inputs += (f"\t\t\t\t\t\tSceneInput{MAX_WORDS + 1} = Input {{ SourceOp = \"{CAM}\", "
                 "Source = \"Output\", },\n")

cam_inputs_ind = cam_inputs.replace("\n\t\t\t\t\t", "\n\t\t\t\t\t\t")
cam_inputs_ind = "\t" + cam_inputs_ind
uc_ind = "\t" + uc.replace("\n\t\t\t\t\t", "\n\t\t\t\t\t\t")

published = [
    ("Words", CAM, "Words", "Text"),
    ("Font", "CTT_Word1", "Font", "Font"),
    ("Style", "CTT_Word1", "Style", "Style"),
]
pub = ""
n = 1
for _id, op, src, name in published:
    pub += f"\t\t\t\tInput{n} = InstanceInput {{ SourceOp = \"{op}\", Source = \"{src}\", Name = {q(name)}, }},\n"
    n += 1
for c in ("Red", "Green", "Blue"):
    pub += (f"\t\t\t\tInput{n} = InstanceInput {{ SourceOp = \"CTT_Color\", Source = \"TopLeft{c}\", "
            f"Name = \"Text Color\", ControlGroup = 4, Default = 1, }},\n")
    n += 1
for name, label, d, *_ in USER:
    pub += (f"\t\t\t\tInput{n} = InstanceInput {{ SourceOp = \"{CAM}\", Source = \"{name}\", "
            f"Name = {q(label)}, Default = {d}, }},\n")
    n += 1

doc = f"""{{
\tTools = ordered() {{
\t\tCameraTypo3D = MacroOperator {{
\t\t\tCtrlWZoom = false,
\t\t\tInputs = ordered() {{
{pub}\t\t\t}},
\t\t\tOutputs = {{
\t\t\t\tMainOutput1 = InstanceOutput {{ SourceOp = "CTT_Color", Source = "Output", }},
\t\t\t}},
\t\t\tViewInfo = GroupInfo {{ Pos = {{ 0, 0 }} }},
\t\t\tTools = ordered() {{
{tools}\t\t\t\t{CAM} = Camera3D {{
\t\t\t\t\tInputs = {{
{cam_inputs_ind}\t\t\t\t\t}},
\t\t\t\t\tViewInfo = OperatorInfo {{ Pos = {{ 165, {(MAX_WORDS + 1) * 33} }} }},
\t\t\t\t\tUserControls = ordered() {{
{uc_ind}\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t\tCTT_Merge3D = Merge3D {{
\t\t\t\t\tInputs = {{
{merge_inputs}\t\t\t\t\t}},
\t\t\t\t\tViewInfo = OperatorInfo {{ Pos = {{ 330, 200 }} }},
\t\t\t\t}},
\t\t\t\tCTT_Render = Renderer3D {{
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tUseFrameFormatSettings = Input {{ Value = 1, }},
\t\t\t\t\t\tSceneInput = Input {{ SourceOp = "CTT_Merge3D", Source = "Output", }},
\t\t\t\t\t}},
\t\t\t\t\tViewInfo = OperatorInfo {{ Pos = {{ 440, 200 }} }},
\t\t\t\t}},
\t\t\t\tCTT_Color = Background {{
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tEffectMask = Input {{ SourceOp = "CTT_Render", Source = "Output", }},
\t\t\t\t\t\tUseFrameFormatSettings = Input {{ Value = 1, }},
\t\t\t\t\t\tTopLeftRed = Input {{ Value = 1, }},
\t\t\t\t\t\tTopLeftGreen = Input {{ Value = 1, }},
\t\t\t\t\t\tTopLeftBlue = Input {{ Value = 1, }},
\t\t\t\t\t}},
\t\t\t\t\tViewInfo = OperatorInfo {{ Pos = {{ 550, 200 }} }},
\t\t\t\t}},
\t\t\t}},
\t\t}},
\t}},
\tActiveTool = "CameraTypo3D"
}}
"""
OUT.write_text(doc)
print("wrote", OUT, len(doc), "bytes")
