import React from 'react';

function Timeline({ analysisData, duration, onMarkerClick }) {
  if (!analysisData || !duration) {
    return null; // Don't render if there's no data or duration
  }

  // A helper to get unique objects to avoid cluttering the timeline
  const getUniqueObjects = () => {
    const seen = new Set();
    const uniqueObjects = [];
    for (const frame of analysisData) {
      for (const obj of frame.objects) {
        if (!seen.has(obj.class_name)) {
          seen.add(obj.class_name);
          uniqueObjects.push({
            name: obj.class_name,
            timestamp: frame.timestamp,
          });
        }
      }
    }
    return uniqueObjects;
  };

  const uniqueObjects = getUniqueObjects();

  return (
    <div className="w-full max-w-lg mt-4">
      <h3 className="text-lg font-semibold mb-2 text-gray-700">Smart Timeline</h3>
      <div className="relative w-full h-8 bg-gray-200 rounded-lg">
        {/* The base timeline bar */}
        <div className="absolute top-0 left-0 h-full w-full bg-gray-300 rounded-lg"></div>

        {/* Render a marker for each unique object's first appearance */}
        {uniqueObjects.map((obj, index) => {
          const leftPercentage = (obj.timestamp / duration) * 100;
          return (
            <div
              key={index}
              className="absolute top-0 h-full flex items-center"
              style={{ left: `${leftPercentage}%` }}
              title={`${obj.name} appears at ${obj.timestamp.toFixed(2)}s`}
              onClick={() => onMarkerClick(obj.timestamp)}
            >
              {/* The marker itself */}
              <div className="w-1 h-full bg-blue-500 cursor-pointer hover:bg-blue-700"></div>
              {/* The label */}
              <span className="ml-2 text-xs text-gray-600 bg-white bg-opacity-75 px-1 rounded">
                {obj.name}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default Timeline;