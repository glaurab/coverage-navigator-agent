"""Three safety controls, layered because each one fails differently.

They are not redundant. Each catches a class the others structurally cannot:

``ModelArmorPlugin``
    A managed classifier at the model boundary, both directions. Catches what
    no pattern can -- prompt injection, jailbreaks, unsafe categories --
    including injection arriving inside a retrieved public document. Fails
    open by default, on the reasoning in :mod:`app.config.safety`.

``ConstitutionJudgePlugin``
    A second model reading the reply against this agent's own hard rules, which
    a general-purpose classifier knows nothing about: screening stated as
    determination, medical advice, immigration speculation, internal names.
    Gated behind a deterministic prefilter so it costs nothing on the turns
    that ask which county somebody lives in. Rewrites rather than blocks.

``PiiArgumentPlugin``
    Offline regex over every tool argument, so constitution rule 4 is enforced
    rather than requested. Deterministic and free, which is what a control on
    the path into session state, the application package and BigQuery has to
    be.

The order they are registered in is the order they run: classifier, then judge,
then -- on the tool path rather than the model path -- redaction. The human gate
is not here; it lives in ``submit_benefit_application_package``, bound to a
package hash, because approval is a property of the action and not of a plugin.
"""

from app.safety.judge import ConstitutionJudgePlugin
from app.safety.model_armor import ModelArmorPlugin
from app.safety.pii import PiiArgumentPlugin

__all__ = [
    "ConstitutionJudgePlugin",
    "ModelArmorPlugin",
    "PiiArgumentPlugin",
]
