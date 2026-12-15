"""Independent handover tools. The user describes business roles without knowing API keys."""
import random
from .io import fingerprint
from .pilot import field

# record / measured object / staff role / other role
CONTEXTS={
    "campground":("pitch reservation","tent rope","ranger","camper"),
    "museum":("gallery installation","mounting rail","curator","installer"),
    "festival":("stall booking","display cable","vendor","coordinator"),
    "laundry":("laundry order","drying line","attendant","customer"),
    "factory":("production run","metal strip","machinist","foreman"),
    "theatre":("stage setup","curtain cord","director","stagehand"),
    "parking":("parking permit","barrier arm","inspector","motorist"),
    "grocery":("grocery delivery","packing ribbon","shopper","courier"),
    "volunteering":("volunteer shift","signage cord","volunteer","supervisor"),
    "courier":("parcel collection","parcel strap","sender","courier"),
    "bakery":("cake order","box ribbon","baker","buyer"),
    "farmers_market":("market stand reservation","awning cord","grower","manager"),
    "music_studio":("recording session","audio cable","engineer","performer"),
    "catering":("catering order","buffet runner","chef","organizer"),
    "marina":("berth assignment","mooring line","skipper","dockmaster"),
    "nature_reserve":("trail visit","marker rope","guide","hiker"),
    "planetarium":("sky show","projector cable","presenter","technician"),
    "sign_printing":("print job","vinyl roll","printer","client"),
    "hotel":("room reservation","curtain track","guest","concierge"),
    "recycling":("collection round","binding wire","collector","dispatcher")}

KEYS={
    "ref":("job_key","serial","docket","record_tag","slip_id","job_ref"),
    "contact":("person","contact_name","liaison","reach","point_of_contact","name_line"),
    "caption":("heading","display","caption","banner","legend","top_line"),
    "amount":("metric","quantity","number","numeric_slot","reading_value","numeric_entry"),
    "access":("read_access","visibility","share_with","audience","permission","scope"),
    "notice":("alert","email_contact","mail","notify_contact","send_mail","email_enabled"),
    "day":("date_line","stamp","date_label","calendar_day","date_entry","on_date"),
    "charges":("cost_lines","charges","charge_list","bill_lines","bill","breakdown")}

def scenario(domain):
    job,measure,left,right=CONTEXTS[domain]
    return dict(job=job,measure=measure,left=left,right=right)


def panel_tool(domain,rename=False,reorder=False):
    rng=random.Random(fingerprint(["handover.schema.1",domain]))
    v=scenario(domain)
    names={k:rng.sample(options,2)[int(rename)] for k,options in KEYS.items()}
    code=domain[:2].upper()+domain[-1].upper()
    access={"owner":code+rng.choice(["-O","-SELF","-1"]),
        "staff":code+rng.choice(["-T","-TEAM","-2"]),"public":code+rng.choice(["-P","-ALL","-3"])}
    descriptions={
        "owner":"only the owner can read it",
        "staff":"staff alone can read it",
        "public":"anyone can read it"}
    order=list(descriptions)
    rng.shuffle(order)
    mapping=". ".join(access[k]+" means "+descriptions[k] for k in order)
    specs={
        "ref":field("string","Reference for this "+v["job"]+", using the requested spelling."),
        "contact":field("string","Name of the designated contact. Possible roles include "+v["left"]+" and "+v["right"]+"."),
        "caption":field("string","Printed caption for the "+v["job"]+". If a price or length is requested here, store only the formatted number as text."),
        "amount":field("number","Single numeric entry on the slip. Use the requested measure, rate or charge and units."),
        "access":field("string","Read access for this "+v["job"]+". "+mapping+".",enum=[access[k] for k in order]),
        "notice":field("boolean","Whether to email the contact a notification about this "+v["job"]+"."),
        "day":field("string","Date shown on the slip, in the requested notation."),
        "charges":field("array","Ordered itemized charges for this "+v["job"]+".",items={
            "type":"object","required":["line","cost"],"properties":{
                "line":field("string","Exact charge identifier."),
                "cost":field("number","Charge amount for this line.")}})}
    order=list(names)
    rng.shuffle(order)
    if reorder:order.reverse()
    tool=dict(name=("amend_"+domain+"_sheet" if rename else "edit_"+domain+"_slip"),
        description="Edit the handover slip for the current "+v["job"]+
        ". Only supply fields the user asks to update. Unmentioned fields stay as they are.",
        parameters={names[k]:specs[k] for k in order},required=[])
    return tool,names,access
