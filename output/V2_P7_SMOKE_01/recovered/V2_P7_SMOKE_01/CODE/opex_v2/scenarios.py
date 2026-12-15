"""Frozen TRAIN-only scenarios. Every family supports all four directions."""
from .pilot import field


# Each row gives one business context, a concrete record, a counted item,
# an accountable role, a counterpart and a measurable length.
DOMAINS = {
    "invoice":("billing","invoice","billed item","issuer","buyer","shipment length"),
    "calendar":("event planning","event","attendee","organizer","host","stage width"),
    "catalog":("merchandising","catalog listing","item","supplier","retailer","product width"),
    "shipping":("dispatch","shipment","parcel","sender","recipient","parcel length"),
    "library":("library acquisitions","acquisition","book","donor","librarian","shelf width"),
    "workshop":("repair scheduling","repair order","part","technician","customer","cable length"),
    "transit":("charter operations","charter","passenger","dispatcher","driver","vehicle length"),
    "weather":("weather station maintenance","station visit","sensor","inspector","operator","mast height"),
    "tickets":("box office","booking","ticket","agent","purchaser","banner width"),
    "contacts":("conference networking","meetup","guest","coordinator","sponsor","booth width"),
    "warehouse":("warehouse operations","stock movement","carton","picker","receiver","rack width"),
    "appointment":("clinic scheduling","clinic session","patient","scheduler","clinician","room width"),
    "campaign":("advertising","ad placement","poster","designer","client","poster height"),
    "rental":("equipment hire","rental agreement","rented item","owner","renter","equipment width"),
    "inventory":("stock control","inventory check","unit","counter","supervisor","aisle width"),
    "payments":("payroll processing","pay run","payment","preparer","approver","printed slip width"),
}

SETTING = {
    "staff only":"internal","visible to everyone":"public","just the owner":"private",
    "lowest charge first":"cost_asc","highest charge first":"cost_desc",
    "latest date first":"date_desc","earliest date first":"date_asc",
    "immediate attention":"urgent","next normal cycle":"routine","no deadline":"defer"}
KEYS = {
    "text":("note","memo","display_text","label"),
    "number":("amount","value","reading","figure"),
    "mode":("preference","option","setting","policy"),
    "notice":("notify","send_alert","reminder","send_notice"),
    "date":("date_text","day","date","effective_date"),
    "code":("reference","record_ref","ref","identifier"),
    "rows":("lines","details","items","entries"),
}


def context(domain):
    sector,record,noun,left,right,measure = DOMAINS[domain]
    return dict(sector=sector,record=record,unit=noun,units=noun+"s",
                left=left,right=right,measure=measure)


def make_tool(domain,version):
    """Version changes field names/order, never the requested operation."""
    import random
    from .io import fingerprint
    rng = random.Random(fingerprint([domain,version,"tool.v2"]))
    names = {k:rng.choice(v) for k,v in KEYS.items()}
    ctx = context(domain)
    settings = list(SETTING.values())
    rng.shuffle(settings)
    mode_desc = "Requested setting. "+". ".join(
        code+" = "+meaning for meaning,code in SETTING.items())+"."
    specs = {
        "text":field("string","Text for the record, in the requested form. Use for names, notes and formatted amounts."),
        "number":field("number","Numeric entry for this update, in the units requested."),
        "mode":field("string",mode_desc,enum=settings),
        "notice":field("boolean","Whether to send a notification for this record."),
        "date":field("string","Calendar date in the requested notation."),
        "code":field("string","Reference for this record, in the requested form."),
        "rows":field("array","Individual charges in the given order.",items={
            "type":"object","required":["ref","amount"],"properties":{
                "ref":field("string","Exact line identifier."),
                "amount":field("number","Requested charge for this line.")}})}
    order=list(names)
    rng.shuffle(order)
    tool=dict(name="update_"+domain+"_"+("log" if version==0 else "details"),
        description="Update the current "+ctx["record"]+" in "+ctx["sector"]+
            ". Include only the requested fields. Existing values are unchanged when omitted.",
        required=[],parameters={names[k]:specs[k] for k in order})
    return tool,names
