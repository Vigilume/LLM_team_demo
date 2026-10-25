import json
import sys

from tools import match_frame_to_event

result = match_frame_to_event(sys.argv[1])
print(json.dumps(result, ensure_ascii=False, indent=2))