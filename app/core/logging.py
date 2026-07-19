import logging
from app.core.config import get_settings
settings = get_settings()
def configure_logging():
	"""
    	how to use this logger:
		eg: 
		import logging
		logger  = logging.getLogger(__name__)
		logger.info("Loading pdf ")
		logger.warning("large File Uploaded")
		logger.error("embedding failed")
    """
	logging.basicConfig(

		level=settings.LOG_LEVEL,

		format=(
			"%(asctime)s "
			"%(levelname)s "
			"%(name)s "
			"%(message)s"
		),
	)
    
	